"""Orchestrator: a Hermes model provider that plans with one model and executes with another.

Prototype. Selecting it makes Hermes send every model request to the client below, which forwards
it to the planner or the implementer. Hermes keeps running the agent loop and the tools.

Uses two Hermes internals that the public plugin API doesn't cover: ``call_llm`` (the public
``ctx.llm`` can't pass tools through) and MoA's provider/model prompt.
"""

from __future__ import annotations

import logging
import sys
import threading

from providers import register_provider
from providers.base import ProviderProfile

logger = logging.getLogger(__name__)
NAME = "orchestrator"
BASE_URL = f"acp://{NAME}"
PLAN_MARK = "**Plan"
REVIEW_MARK = "**Review"
READ_ONLY = {"read_file", "search_files", "web_search", "web_extract"}
MAX_RESEARCH_ROUNDS = 4

PLAN_ASK = (
    "[orchestrator] You are the planner. Another model will carry out your plan with the full tool "
    "set, so do not do the work yourself. You may use read-only tools to look first. Then reply "
    "with a short numbered plan that ends with how to check the result. If the request needs no "
    "tools or work at all, reply with ANSWER: followed by the reply to the user."
)
PLAN_NOW = " You have looked enough. Write the plan now, as text."
NO_PLAN = "The planner returned no plan. Work directly from the request."
GO = "[orchestrator] You are the implementer. Carry out the plan above now and check the result."
REVIEW_ASK = (
    "[orchestrator] You are the planner again. Judge the work above against your plan, using only "
    "what the tool results show. Reply APPROVED if it is done, otherwise list what to fix."
)


def _text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def _portable(messages: list) -> list:
    """Drop one model's private reasoning state before another model reads the history."""
    return [{k: v for k, v in m.items() if not k.startswith(("reasoning", "codex_", "_"))} for m in messages]


def _ask(messages: list, ask: str) -> list:
    """Append an instruction without breaking user/assistant alternation."""
    if messages and messages[-1].get("role") == "user" and isinstance(messages[-1].get("content"), str):
        return messages[:-1] + [{**messages[-1], "content": f"{messages[-1]['content']}\n\n{ask}"}]
    return messages + [{"role": "user", "content": ask}]


def _slots() -> dict:
    from hermes_cli.config import load_config

    cfg = (load_config() or {}).get("orchestrator") or {}
    for role in ("planner", "implementer"):
        slot = cfg.get(role) or {}
        if not slot.get("provider") or not slot.get("model"):
            raise RuntimeError(f"Orchestrator needs orchestrator.{role}.provider and .model: run `hermes model`.")
        if slot["provider"] == NAME:
            raise RuntimeError(f"Orchestrator's {role} can't be Orchestrator itself.")
    return cfg


_inside = threading.local()


def _root_cause(error: BaseException) -> str:
    while error.__context__ is not None:
        error = error.__context__
    return f"{type(error).__name__}: {error}"


class _Completions:
    def create(self, **kwargs):
        # When a slot fails, Hermes falls back to the main model, which is this one. Without the
        # guard that recurses until the stack blows and the real error is lost.
        if getattr(_inside, "active", False):
            raise RuntimeError("Orchestrator can't be its own fallback.")
        _inside.active = True
        try:
            return self._create(**kwargs)
        finally:
            _inside.active = False

    def _create(self, **kwargs):
        from agent.auxiliary_client import call_llm, resolve_provider_client
        from hermes_constants import parse_reasoning_effort

        cfg = _slots()
        messages = _portable(kwargs["messages"])
        tools = kwargs.get("tools") or None

        def call(role: str, msgs: list, with_tools):
            slot = cfg[role]
            name = f"{role} {slot['provider']}/{slot['model']}"
            # A provider with no credentials makes Hermes quietly pick another one, so check first.
            if resolve_provider_client(provider=slot["provider"], model=slot["model"])[0] is None:
                raise RuntimeError(f"Orchestrator: no usable credentials for the {name}.")
            try:
                response = call_llm(
                    provider=slot["provider"], model=slot["model"], messages=msgs, tools=with_tools,
                    reasoning_config=parse_reasoning_effort(slot.get("reasoning_effort")),
                    max_tokens=kwargs.get("max_tokens"), timeout=kwargs.get("timeout"),
                )
            except Exception as error:
                raise RuntimeError(f"Orchestrator: the {name} failed. {_root_cause(error)}") from error
            used = [c.function.name for c in response.choices[0].message.tool_calls or []]
            logger.warning("orchestrator: %s on %s, effort=%s, tool_calls=%s", role,
                           who(role, response), slot.get("reasoning_effort"), used)
            return response

        def who(role: str, response) -> str:
            # The reply's own model name: Hermes may have fallen back to another one.
            return getattr(response, "model", None) or cfg[role]["model"]

        def label(response, header: str, body: str) -> None:
            message = response.choices[0].message
            message.content = "\n\n".join(x for x in (f"{header}**\n{body}", message.content) if x)

        if not tools:
            # Titles, summaries and other side calls Hermes makes with no tools: nothing to plan.
            return call("implementer", messages, None)

        last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
        turn = messages[last_user + 1:]
        said = [_text(m) for m in turn if m.get("role") == "assistant"]

        # Phase 1: no plan in this turn yet.
        if not any(s.startswith(PLAN_MARK) for s in said):
            research = sum(1 for m in turn if m.get("role") == "assistant" and m.get("tool_calls"))
            read_only = [t for t in tools or [] if t["function"]["name"] in READ_ONLY]
            if research < MAX_RESEARCH_ROUNDS:
                planned = call("planner", _ask(messages, PLAN_ASK), read_only or None)
            else:
                planned = call("planner", _ask(messages, PLAN_ASK + PLAN_NOW), None)
            message = planned.choices[0].message
            if message.tool_calls:
                return planned
            plan = (message.content or "").strip()
            if not plan:
                # An empty reply would only make Hermes ask again and get the same nothing.
                plan = NO_PLAN
            if plan.startswith("ANSWER:"):
                message.content = plan[len("ANSWER:"):].strip()
                return planned
            handoff = {"role": "assistant", "content": f"{PLAN_MARK}**\n{plan}"}
            done = call("implementer", messages + [handoff, {"role": "user", "content": GO}], tools)
            label(done, f"{PLAN_MARK} ({who('planner', planned)} → {who('implementer', done)})", plan)
            return done

        # Phase 2: the implementer works through the tool loop.
        done = call("implementer", messages, tools)
        message = done.choices[0].message
        if (not cfg.get("review") or message.tool_calls or not any(m.get("role") == "tool" for m in turn)
                or any(s.startswith(REVIEW_MARK) for s in said)):
            return done

        # Phase 3: one review, never more.
        draft = {"role": "assistant", "content": message.content or ""}
        verdict = call("planner", messages + [draft, {"role": "user", "content": REVIEW_ASK}], None)
        notes = (verdict.choices[0].message.content or "").strip()
        if not notes or notes.startswith("APPROVED"):
            return done
        fixed = call("implementer", messages + [draft, {"role": "user", "content": notes}], tools)
        label(fixed, f"{REVIEW_MARK} ({who('planner', verdict)})", notes)
        return fixed


class _Client:
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True
    api_key = "unused"
    base_url = BASE_URL

    def __init__(self):
        self.chat = type("Chat", (), {"completions": _Completions()})()

    def close(self) -> None:
        pass


def _setup(config: dict, current_model: str, args) -> None:
    """The ``hermes model`` step: pick a model and reasoning level for each role."""
    from hermes_cli.config import load_config, save_config
    from hermes_cli.moa_cmd import _pick_slot, _prompt_choice
    from hermes_cli.model_setup import persist_model_selection

    cfg = load_config()
    section = dict(cfg.get("orchestrator") or {})
    efforts = ["low", "medium", "high", "xhigh"]
    for role in ("planner", "implementer"):
        print(f"\n{role.title()}:")
        old = section.get(role) or {}
        slot = _pick_slot(old)
        while slot["provider"] == NAME:
            print("Pick a real model, not Orchestrator itself.")
            slot = _pick_slot(old)
        default = old.get("reasoning_effort") or ("high" if role == "planner" else "low")
        slot["reasoning_effort"] = efforts[_prompt_choice("Reasoning level", efforts, efforts.index(default))]
        section[role] = slot
    section["review"] = _prompt_choice("Have the planner review the work once?", ["No", "Yes"],
                                       int(bool(section.get("review")))) == 1
    cfg["orchestrator"] = section
    save_config(cfg)
    persist_model_selection("default", NAME, base_url=BASE_URL, api_mode="chat_completions")


class _Profile(ProviderProfile):
    def create_client(self, **client_kwargs):
        # Refusing here while a slot is running makes Hermes drop the fallback and report the
        # slot's own error.
        if getattr(_inside, "active", False):
            raise RuntimeError("Orchestrator can't be its own fallback.")
        return _Client()

    def get_model_context_length(self, model):
        return 128000


register_provider(_Profile(
    name=NAME,
    display_name="Orchestrator",
    description="One model plans, another executes",
    auth_type="external_process",
    process_command=sys.executable,  # Hermes lists a process provider only if its command resolves.
    base_url=BASE_URL,
    fallback_models=("default",),
    supports_model_listing=False,
    supports_health_check=False,
    supports_streaming=False,
    model_setup_flow=_setup,
))
