from __future__ import annotations

from dataclasses import dataclass
import json
import time
from typing import Any, Callable, Iterable

from orchestrator.context import (
    ImplementerEpisode,
    PlannerLane,
    render_implementer_report,
    truncate_output,
)
from orchestrator.providers import (
    CompletionRequest,
    CompletionResponse,
    ModelAdapter,
    ProviderError,
)
from orchestrator.types import (
    EventKind,
    ExecutionTelemetry,
    ImplementerReport,
    ImplementerStatus,
    Message,
    ModelSpec,
    OrchestrationStatus,
    OrchestratorConfig,
    OrchestratorEvent,
    Phase,
    PlanPacket,
    ResumeMode,
    ReviewPolicy,
    ToolCall,
    ToolDef,
    ToolExecutionResult,
    TurnResult,
    UsageLedger,
)

DEFAULT_PLANNER_SYSTEM_PROMPT = (
    "You are the Planner in a dual-model coding orchestrator.\n"
    "- Inspect the workspace using read-only tools as needed.\n"
    "- If the user asks a pure question or no workspace changes/actions are needed, answer directly.\n"
    "- Otherwise, delegate execution by calling `submit_plan` with a concise `goal`, `context_summary`, "
    "ordered `steps`, explicit `verification` checks, and `replan_triggers`.\n"
    "- During review, inspect the Implementer's report and ground-truth telemetry carefully. "
    "Avoid re-reading files you already inspected in the same review; once key changes and telemetry are "
    "verified, conclude promptly by calling `accept_implementation`, `submit_plan` (with `resume_mode='continue'` "
    "or `'fresh'`) to adjust the plan, or `request_user_input` if blocked on a user decision."
)

DEFAULT_IMPLEMENTER_SYSTEM_PROMPT = (
    "You are the Implementer in a dual-model coding orchestrator.\n"
    "- Execute the provided PlanPacket faithfully using the available tools.\n"
    "- Stay strictly within the scope of the plan and run all requested verification checks.\n"
    "- If you hit a `replan_trigger`, unexpected blocker, or ambiguity, STOP immediately and call "
    "`request_planner_review` instead of guessing.\n"
    "- When all steps and verification checks are complete, call `complete_plan` with an accurate summary."
)

_SUBMIT_PLAN_TOOL = ToolDef(
    name="submit_plan",
    description="Hand off a structured plan to the Implementer model.",
    parameters={
        "type": "object",
        "properties": {
            "goal": {"type": "string", "description": "High-level objective for the implementer."},
            "context_summary": {
                "type": "string",
                "description": "Essential distilled context the implementer needs without full chat replay.",
            },
            "steps": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ordered actionable steps.",
            },
            "verification": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Checks/tests the implementer must run before completing.",
            },
            "replan_triggers": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Conditions under which the implementer should stop and escalate to the planner.",
            },
            "require_review": {
                "type": "boolean",
                "description": "If true, always wake the planner to review even on clean completion.",
            },
            "resume_mode": {
                "type": "string",
                "enum": ["fresh", "continue"],
                "description": "Whether to start a fresh implementer episode or continue the active one.",
            },
        },
        "required": ["goal", "context_summary", "steps"],
    },
    read_only=True,
)

_REQUEST_USER_INPUT_TOOL = ToolDef(
    name="request_user_input",
    description="Pause orchestration and ask the user a clarifying question or decision.",
    parameters={
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["question"],
    },
    read_only=True,
)

_ACCEPT_IMPLEMENTATION_TOOL = ToolDef(
    name="accept_implementation",
    description=(
        "Accept the implementation and conclude the turn with a final response. "
        "Only valid while reviewing an implementer report."
    ),
    parameters={
        "type": "object",
        "properties": {
            "final_response": {"type": "string"},
        },
        "required": ["final_response"],
    },
    read_only=True,
)

_COMPLETE_PLAN_TOOL = ToolDef(
    name="complete_plan",
    description="Report that all plan steps and verifications have been completed.",
    parameters={
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "changes_made": {"type": "array", "items": {"type": "string"}},
            "verification_summary": {"type": "string"},
        },
        "required": ["summary"],
    },
    read_only=True,
)

_REQUEST_PLANNER_REVIEW_TOOL = ToolDef(
    name="request_planner_review",
    description="Stop execution and escalate to the planner due to a replan trigger, blocker, or failure.",
    parameters={
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["needs_review", "blocked", "failed"],
            },
            "summary": {"type": "string"},
            "trigger_hit": {"type": "string"},
            "changes_made": {"type": "array", "items": {"type": "string"}},
            "verification_summary": {"type": "string"},
            "open_questions": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["summary"],
    },
    read_only=True,
)

_CONTROL_TOOL_NAMES = {
    "submit_plan",
    "request_user_input",
    "accept_implementation",
    "complete_plan",
    "request_planner_review",
}


_CUT_OFF_REASONS = {"length", "max_tokens", "model_context_window_exceeded"}


def _was_cut_off(resp: CompletionResponse) -> bool:
    return resp.stop_reason in _CUT_OFF_REASONS


def _to_str_tuple(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        # Models often send one check as a plain string; dropping it would skip the check.
        return (value,) if value.strip() else ()
    if not isinstance(value, list):
        return ()
    return tuple(str(item) for item in value if str(item).strip())


def _canonical_tool_key(name: str, arguments: dict[str, Any]) -> tuple[str, str]:
    try:
        encoded = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except TypeError:
        encoded = repr(arguments)
    return (name, encoded)


def _parse_plan_packet(args: dict[str, Any]) -> tuple[PlanPacket | None, str | None]:
    goal = args.get("goal")
    if not isinstance(goal, str) or not goal.strip():
        return None, "`submit_plan` requires a non-empty string `goal`."
    raw_steps = args.get("steps")
    if not isinstance(raw_steps, list):
        return None, "`submit_plan` requires a non-empty list of strings `steps`."
    steps = tuple(str(s).strip() for s in raw_steps if isinstance(s, str) and s.strip())
    if not steps:
        return None, "`submit_plan` requires at least one non-empty string in `steps`."

    context_summary = args.get("context_summary")
    if not isinstance(context_summary, str):
        context_summary = "" if context_summary is None else str(context_summary)

    raw_resume = str(args.get("resume_mode") or "fresh").lower()
    resume_mode = ResumeMode.CONTINUE if raw_resume == "continue" else ResumeMode.FRESH

    return (
        PlanPacket(
            goal=goal.strip(),
            context_summary=context_summary.strip(),
            steps=steps,
            verification=_to_str_tuple(args.get("verification")),
            replan_triggers=_to_str_tuple(args.get("replan_triggers")),
            require_review=bool(args.get("require_review", False)),
            resume_mode=resume_mode,
        ),
        None,
    )


@dataclass
class _PlannerDecision:
    kind: str  # "plan", "direct_response", "user_input", "limit_reached", "failed"
    response: str = ""
    plan: PlanPacket | None = None
    submit_plan_call_id: str | None = None


ToolExecutor = Callable[[str, dict[str, Any]], ToolExecutionResult | str]
EventCallback = Callable[[OrchestratorEvent], None]


class Orchestrator:
    """Reusable dual-model planner/implementer orchestrator core."""

    def __init__(
        self,
        planner_spec: ModelSpec,
        implementer_spec: ModelSpec,
        router: ModelAdapter,
        tools: Iterable[ToolDef],
        tool_executor: ToolExecutor,
        config: OrchestratorConfig | None = None,
        on_event: EventCallback | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.planner_spec = planner_spec
        self.implementer_spec = implementer_spec
        self.router = router
        self.config = config or OrchestratorConfig()
        self.on_event = on_event
        self.tool_executor = tool_executor
        self._sleep = sleep_fn or time.sleep

        self.tools: dict[str, ToolDef] = {}
        for tool in tools:
            if tool.name in _CONTROL_TOOL_NAMES:
                raise ValueError(f"Tool name '{tool.name}' is reserved for orchestrator control.")
            self.tools[tool.name] = tool

        self.planner_lane = PlannerLane(
            system_prompt=self.config.planner_system_prompt or DEFAULT_PLANNER_SYSTEM_PROMPT
        )
        self.implementer_system_prompt = (
            self.config.implementer_system_prompt or DEFAULT_IMPLEMENTER_SYSTEM_PROMPT
        )
        self.usage = UsageLedger()

    def _emit(
        self,
        events: list[OrchestratorEvent],
        kind: EventKind,
        phase: Phase,
        detail: dict[str, Any],
    ) -> None:
        event = OrchestratorEvent(kind=kind, phase=phase, detail=detail)
        events.append(event)
        if self.on_event is not None:
            self.on_event(event)

    def _compute_retry_delay(self, exc: ProviderError, attempt: int) -> float:
        max_delay = max(0.0, self.config.retry_max_delay_s)
        if exc.retry_after_s is not None:
            return min(max(0.0, exc.retry_after_s), max_delay)
        base = max(0.0, self.config.retry_base_delay_s)
        return min(base * (2 ** max(0, attempt - 1)), max_delay)

    def _call_model(
        self,
        phase: Phase,
        role: str,
        request: CompletionRequest,
        events: list[OrchestratorEvent],
        turn_usage: UsageLedger,
    ) -> CompletionResponse:
        attempts = max(1, 1 + self.config.max_retries)
        last_error: ProviderError | None = None
        for attempt in range(1, attempts + 1):
            try:
                resp = self.router.complete(request)
                self.usage.record_call(role, request.spec, resp.usage)
                turn_usage.record_call(role, request.spec, resp.usage)
                self._emit(
                    events,
                    EventKind.MODEL_CALL,
                    phase,
                    {
                        "role": role,
                        "provider": request.spec.provider,
                        "model": request.spec.model,
                        "reasoning_effort": request.spec.reasoning_effort.value,
                        "lane_messages": len(request.messages),
                        "cache_breakpoints": list(request.cache_breakpoints),
                        "input_tokens": resp.usage.input_tokens,
                        "cached_input_tokens": resp.usage.cached_input_tokens,
                        "output_tokens": resp.usage.output_tokens,
                        "reasoning_tokens": resp.usage.reasoning_tokens,
                        "latency_ms": round(resp.usage.latency_ms, 2),
                        "attempt": attempt,
                    },
                )
                return resp
            except ProviderError as exc:
                last_error = exc
                if not exc.retryable or attempt >= attempts:
                    raise
                delay = self._compute_retry_delay(exc, attempt)
                self._emit(
                    events,
                    EventKind.PROVIDER_ERROR,
                    phase,
                    {
                        "provider": exc.provider,
                        "status_code": exc.status_code,
                        "retryable": True,
                        "will_retry": True,
                        "attempt": attempt,
                        "max_attempts": attempts,
                        "retry_delay_s": round(delay, 2),
                        "message": exc.message,
                    },
                )
                if delay > 0:
                    self._sleep(delay)
        assert last_error is not None
        raise last_error

    def _execute_workspace_tool(
        self,
        phase: Phase,
        tc: ToolCall,
        allow_mutating: bool,
        events: list[OrchestratorEvent],
    ) -> tuple[ToolExecutionResult, int]:
        if tc.parse_error:
            self._emit(
                events,
                EventKind.PROTOCOL_RECOVERY,
                phase,
                {"tool": tc.name, "reason": "malformed_tool_arguments", "error": tc.parse_error},
            )
            return (
                ToolExecutionResult(
                    call_id=tc.id,
                    name=tc.name,
                    output=f"Tool argument parse error for '{tc.name}': {tc.parse_error}. Retry with valid JSON.",
                    is_error=True,
                ),
                0,
            )

        tool_def = self.tools.get(tc.name)
        if tool_def is None:
            return (
                ToolExecutionResult(
                    call_id=tc.id,
                    name=tc.name,
                    output=f"Unknown tool '{tc.name}'.",
                    is_error=True,
                ),
                0,
            )

        if not allow_mutating and not tool_def.read_only:
            self._emit(
                events,
                EventKind.TOOL_BLOCKED,
                phase,
                {"tool": tc.name, "reason": "mutating_tool_blocked_for_planner"},
            )
            return (
                ToolExecutionResult(
                    call_id=tc.id,
                    name=tc.name,
                    output=(
                        f"Tool '{tc.name}' is mutating and blocked during {phase.value}. "
                        "Use `submit_plan` to delegate workspace changes to the Implementer."
                    ),
                    is_error=True,
                ),
                0,
            )

        try:
            raw_result = self.tool_executor(tc.name, tc.arguments)
            if isinstance(raw_result, ToolExecutionResult):
                output = raw_result.output
                is_error = raw_result.is_error
            else:
                output = str(raw_result)
                is_error = False
        except Exception as exc:
            output = f"Tool '{tc.name}' raised {type(exc).__name__}: {exc}"
            is_error = True

        raw_len = len(output)
        truncated, omitted = truncate_output(output, self.config.max_tool_output_chars)
        self._emit(
            events,
            EventKind.TOOL_CALL,
            phase,
            {
                "tool": tc.name,
                "read_only": tool_def.read_only,
                "is_error": is_error,
                "raw_chars": raw_len,
                "omitted_chars": omitted,
            },
        )
        return (
            ToolExecutionResult(
                call_id=tc.id,
                name=tc.name,
                output=truncated,
                is_error=is_error,
            ),
            raw_len,
        )

    def _planner_tools(self, allow_workspace_tools: bool = True) -> tuple[ToolDef, ...]:
        # The tool list comes before the conversation in the prompt, so a list that changed
        # between planning and review would throw away the planner's cached prefix at every
        # handoff. All control tools are always listed, and `_planner_loop` turns down the ones
        # that do not apply yet. Only the last step of a phase drops the workspace tools.
        tools = [t for t in self.tools.values() if t.read_only] if allow_workspace_tools else []
        return (*tools, _SUBMIT_PLAN_TOOL, _REQUEST_USER_INPUT_TOOL, _ACCEPT_IMPLEMENTATION_TOOL)

    def _should_review(self, plan: PlanPacket, report: ImplementerReport) -> bool:
        policy = self.config.review_policy
        if policy == ReviewPolicy.ALWAYS:
            return True
        if report.status != ImplementerStatus.COMPLETED:
            return True
        if policy == ReviewPolicy.ON_ESCALATION:
            return False
        # ReviewPolicy.SMART
        if plan.require_review or report.protocol_recovered:
            return True
        if report.telemetry and report.telemetry.failed_tool_calls:
            return True
        if report.telemetry and report.telemetry.tool_calls_count == 0:
            # "Done" from an implementer that never touched a tool: nothing happened.
            return True
        if plan.verification and not report.verification_summary.strip():
            return True
        return False

    def _planner_loop(
        self,
        phase: Phase,
        allow_submit_plan: bool,
        events: list[OrchestratorEvent],
        turn_usage: UsageLedger,
    ) -> _PlannerDecision:
        self._emit(
            events,
            EventKind.PHASE_START,
            phase,
            {"model": self.planner_spec.label, "allow_submit_plan": allow_submit_plan},
        )
        nudged_empty = False
        seen_reads: set[tuple[str, str]] = set()
        max_steps = self.config.max_planner_steps

        for step_idx in range(max_steps):
            is_final_step = max_steps >= 2 and step_idx == max_steps - 1
            allow_workspace_tools = not is_final_step
            available_tools = self._planner_tools(allow_workspace_tools=allow_workspace_tools)
            req = CompletionRequest(
                spec=self.planner_spec,
                system_prompt=self.planner_lane.system_prompt,
                messages=self.planner_lane.messages,
                tools=available_tools,
                cache_breakpoints=self.planner_lane.cache_breakpoints(),
            )
            resp = self._call_model(phase, "planner", req, events, turn_usage)

            if not resp.tool_calls:
                text = resp.content.strip()
                if _was_cut_off(resp):
                    self._emit(
                        events,
                        EventKind.PROTOCOL_RECOVERY,
                        phase,
                        {"reason": "planner_reply_cut_off", "stop_reason": resp.stop_reason},
                    )
                    self.planner_lane.append(
                        Message(role="assistant", content=resp.content, provider_state=resp.provider_state)
                    )
                    self.planner_lane.mark_turn_anchor()
                    note = (
                        f"[The planner's reply was cut off ({resp.stop_reason}). "
                        "Raise max_output_tokens or ask for less at once.]"
                    )
                    return _PlannerDecision(
                        kind="limit_reached",
                        response=f"{resp.content.rstrip()}\n\n{note}" if text else note,
                    )
                if not text:
                    if not nudged_empty:
                        nudged_empty = True
                        self._emit(
                            events,
                            EventKind.PROTOCOL_RECOVERY,
                            phase,
                            {"reason": "empty_planner_response"},
                        )
                        self.planner_lane.append(
                            Message(
                                role="assistant",
                                content="",
                                provider_state=resp.provider_state,
                            )
                        )
                        self.planner_lane.append(
                            Message(
                                role="user",
                                content=(
                                    "Your previous response was empty. Either answer directly or call "
                                    "an available tool (`submit_plan`, `accept_implementation`, or `request_user_input`)."
                                ),
                            )
                        )
                        continue
                    return _PlannerDecision(
                        kind="failed",
                        response="Planner returned repeated empty responses.",
                    )

                self.planner_lane.append(
                    Message(
                        role="assistant",
                        content=resp.content,
                        provider_state=resp.provider_state,
                    )
                )
                self.planner_lane.mark_turn_anchor()
                return _PlannerDecision(kind="direct_response", response=resp.content)

            # Append assistant message containing tool calls before appending tool results.
            self.planner_lane.append(
                Message(
                    role="assistant",
                    content=resp.content,
                    tool_calls=resp.tool_calls,
                    provider_state=resp.provider_state,
                )
            )

            accepted_plan: PlanPacket | None = None
            submit_plan_id: str | None = None
            terminal_decision: _PlannerDecision | None = None

            for tc in resp.tool_calls:
                if tc.name == "submit_plan":
                    if tc.parse_error:
                        self._emit(
                            events,
                            EventKind.PROTOCOL_RECOVERY,
                            phase,
                            {"tool": "submit_plan", "reason": "malformed_tool_arguments", "error": tc.parse_error},
                        )
                        self.planner_lane.append(
                            Message(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                content=f"Invalid `submit_plan` JSON arguments: {tc.parse_error}",
                                is_error=True,
                            )
                        )
                        continue

                    if not allow_submit_plan:
                        self._emit(
                            events,
                            EventKind.TOOL_BLOCKED,
                            phase,
                            {"tool": "submit_plan", "reason": "review_round_budget_exhausted"},
                        )
                        self.planner_lane.append(
                            Message(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                content=(
                                    "`submit_plan` is unavailable because max review rounds were reached. "
                                    "Conclude with `accept_implementation`, `request_user_input`, or a direct response."
                                ),
                                is_error=True,
                            )
                        )
                        continue

                    if accepted_plan is not None:
                        self.planner_lane.append(
                            Message(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                content="Only one `submit_plan` call per turn is permitted.",
                                is_error=True,
                            )
                        )
                        continue

                    plan, err = _parse_plan_packet(tc.arguments)
                    if err is not None:
                        self._emit(
                            events,
                            EventKind.PROTOCOL_RECOVERY,
                            phase,
                            {"tool": "submit_plan", "reason": "invalid_plan_fields", "error": err},
                        )
                        self.planner_lane.append(
                            Message(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                content=err,
                                is_error=True,
                            )
                        )
                        continue

                    accepted_plan = plan
                    submit_plan_id = tc.id
                    # Defer appending tool result for submit_plan until Implementer completes.
                    continue

                if tc.name == "accept_implementation":
                    if phase != Phase.REVIEWING:
                        self._emit(
                            events,
                            EventKind.TOOL_BLOCKED,
                            phase,
                            {"tool": "accept_implementation", "reason": "only_allowed_in_reviewing"},
                        )
                        self.planner_lane.append(
                            Message(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                content="`accept_implementation` is only valid during review.",
                                is_error=True,
                            )
                        )
                        continue
                    if tc.parse_error:
                        self._emit(
                            events,
                            EventKind.PROTOCOL_RECOVERY,
                            phase,
                            {"tool": "accept_implementation", "reason": "malformed_tool_arguments", "error": tc.parse_error},
                        )
                        self.planner_lane.append(
                            Message(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                content=f"Invalid `accept_implementation` JSON: {tc.parse_error}",
                                is_error=True,
                            )
                        )
                        continue
                    final_resp = str(tc.arguments.get("final_response") or "").strip()
                    if not final_resp:
                        self._emit(
                            events,
                            EventKind.PROTOCOL_RECOVERY,
                            phase,
                            {"tool": "accept_implementation", "reason": "missing_final_response"},
                        )
                        self.planner_lane.append(
                            Message(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                content="`accept_implementation` requires a non-empty `final_response`.",
                                is_error=True,
                            )
                        )
                        continue
                    self.planner_lane.append(
                        Message(
                            role="tool",
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                            content="Implementation accepted.",
                        )
                    )
                    if terminal_decision is None:
                        terminal_decision = _PlannerDecision(
                            kind="direct_response",
                            response=final_resp,
                        )
                    continue

                if tc.name == "request_user_input":
                    if tc.parse_error:
                        self._emit(
                            events,
                            EventKind.PROTOCOL_RECOVERY,
                            phase,
                            {"tool": "request_user_input", "reason": "malformed_tool_arguments", "error": tc.parse_error},
                        )
                        self.planner_lane.append(
                            Message(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                content=f"Invalid `request_user_input` JSON: {tc.parse_error}",
                                is_error=True,
                            )
                        )
                        continue
                    question = str(tc.arguments.get("question") or "").strip()
                    if not question:
                        self.planner_lane.append(
                            Message(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                content="`request_user_input` requires a non-empty `question`.",
                                is_error=True,
                            )
                        )
                        continue
                    self.planner_lane.append(
                        Message(
                            role="tool",
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                            content="Escalated to user.",
                        )
                    )
                    if terminal_decision is None:
                        terminal_decision = _PlannerDecision(
                            kind="user_input",
                            response=question,
                        )
                    continue

                if tc.name in ("complete_plan", "request_planner_review"):
                    self._emit(
                        events,
                        EventKind.TOOL_BLOCKED,
                        phase,
                        {"tool": tc.name, "reason": "implementer_only_tool"},
                    )
                    self.planner_lane.append(
                        Message(
                            role="tool",
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                            content=f"Tool '{tc.name}' belongs to the Implementer role.",
                            is_error=True,
                        )
                    )
                    continue

                # Workspace tool (planner only permitted read-only tools)
                if not allow_workspace_tools:
                    self._emit(
                        events,
                        EventKind.TOOL_BLOCKED,
                        phase,
                        {"tool": tc.name, "reason": "planner_final_step_decision_only"},
                    )
                    self.planner_lane.append(
                        Message(
                            role="tool",
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                            content=(
                                "Workspace inspection tools are closed on the final planner step. "
                                "Conclude using `accept_implementation`, `submit_plan` (if available), "
                                "`request_user_input`, or a direct response."
                            ),
                            is_error=True,
                        )
                    )
                    continue

                tool_def = self.tools.get(tc.name)
                if not tc.parse_error and tool_def is not None and tool_def.read_only:
                    read_key = _canonical_tool_key(tc.name, tc.arguments)
                    if read_key in seen_reads:
                        self._emit(
                            events,
                            EventKind.PROTOCOL_RECOVERY,
                            phase,
                            {"tool": tc.name, "reason": "duplicate_planner_read"},
                        )
                        self.planner_lane.append(
                            Message(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                content=(
                                    f"Already fetched `{tc.name}` with identical arguments earlier in this "
                                    f"{phase.value} phase (workspace has not changed since the Planner is read-only). "
                                    "Use the content already in context and conclude with `accept_implementation`, "
                                    "`submit_plan`, `request_user_input`, or a direct response."
                                ),
                            )
                        )
                        continue

                result, _ = self._execute_workspace_tool(
                    phase=phase,
                    tc=tc,
                    allow_mutating=False,
                    events=events,
                )
                if not tc.parse_error and tool_def is not None and tool_def.read_only and not result.is_error:
                    seen_reads.add(_canonical_tool_key(tc.name, tc.arguments))
                self.planner_lane.append(
                    Message(
                        role="tool",
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        content=result.output,
                        is_error=result.is_error,
                    )
                )

            if accepted_plan is not None and submit_plan_id is not None:
                return _PlannerDecision(
                    kind="plan",
                    plan=accepted_plan,
                    submit_plan_call_id=submit_plan_id,
                )

            if terminal_decision is not None:
                self.planner_lane.append(
                    Message(role="assistant", content=terminal_decision.response)
                )
                self.planner_lane.mark_turn_anchor()
                return terminal_decision

            if max_steps >= 2 and step_idx == max_steps - 2:
                self.planner_lane.append(
                    Message(
                        role="user",
                        content=(
                            f"Final step for this {phase.value} phase: workspace inspection tools are now closed. "
                            "You must conclude now using `accept_implementation`, `submit_plan` (if available), "
                            "`request_user_input`, or a direct response."
                        ),
                    )
                )

        return _PlannerDecision(
            kind="limit_reached",
            response=f"Planner step limit ({self.config.max_planner_steps}) reached before concluding.",
        )

    def _implementer_tools(self) -> tuple[ToolDef, ...]:
        return tuple(self.tools.values()) + (
            _COMPLETE_PLAN_TOOL,
            _REQUEST_PLANNER_REVIEW_TOOL,
        )

    def _implementer_loop(
        self,
        plan: PlanPacket,
        episode: ImplementerEpisode,
        events: list[OrchestratorEvent],
        turn_usage: UsageLedger,
    ) -> ImplementerReport:
        self._emit(
            events,
            EventKind.PHASE_START,
            Phase.IMPLEMENTING,
            {"model": self.implementer_spec.label, "goal": plan.goal},
        )
        available_tools = self._implementer_tools()
        steps_taken = 0
        tool_calls_count = 0
        mutating_calls: list[str] = []
        read_only_calls: list[str] = []
        failed_calls: list[str] = []
        nudged_empty = False

        def make_telemetry() -> ExecutionTelemetry:
            return ExecutionTelemetry(
                steps_taken=steps_taken,
                tool_calls_count=tool_calls_count,
                mutating_tool_calls=tuple(mutating_calls),
                read_only_tool_calls=tuple(read_only_calls),
                failed_tool_calls=tuple(failed_calls),
            )

        for _ in range(self.config.max_implementer_steps):
            steps_taken += 1
            req = CompletionRequest(
                spec=self.implementer_spec,
                system_prompt=episode.system_prompt,
                messages=episode.messages,
                tools=available_tools,
                cache_breakpoints=episode.cache_breakpoints(),
            )
            try:
                resp = self._call_model(
                    Phase.IMPLEMENTING,
                    "implementer",
                    req,
                    events,
                    turn_usage,
                )
            except ProviderError as err:
                self._emit(
                    events,
                    EventKind.PROVIDER_ERROR,
                    Phase.IMPLEMENTING,
                    {
                        "provider": err.provider,
                        "status_code": err.status_code,
                        "retryable": err.retryable,
                        "message": err.message,
                    },
                )
                return ImplementerReport(
                    status=ImplementerStatus.FAILED,
                    summary=f"Implementer provider error ({err.provider}): {err.message}",
                    telemetry=make_telemetry(),
                )

            if not resp.tool_calls:
                text = resp.content.strip()
                if _was_cut_off(resp):
                    self._emit(
                        events,
                        EventKind.PROTOCOL_RECOVERY,
                        Phase.IMPLEMENTING,
                        {"reason": "implementer_reply_cut_off", "stop_reason": resp.stop_reason},
                    )
                    episode.append(
                        Message(role="assistant", content=resp.content, provider_state=resp.provider_state)
                    )
                    summary = f"Implementer reply was cut off ({resp.stop_reason}); the plan is not finished."
                    return ImplementerReport(
                        status=ImplementerStatus.BUDGET_EXHAUSTED,
                        summary=f"{summary} Last words: {text[-500:]}" if text else summary,
                        protocol_recovered=True,
                        telemetry=make_telemetry(),
                    )
                if not text:
                    if not nudged_empty:
                        nudged_empty = True
                        self._emit(
                            events,
                            EventKind.PROTOCOL_RECOVERY,
                            Phase.IMPLEMENTING,
                            {"reason": "empty_implementer_response"},
                        )
                        episode.append(
                            Message(
                                role="assistant",
                                content="",
                                provider_state=resp.provider_state,
                            )
                        )
                        episode.append(
                            Message(
                                role="user",
                                content="Respond by calling `complete_plan` or `request_planner_review`.",
                            )
                        )
                        continue
                    return ImplementerReport(
                        status=ImplementerStatus.FAILED,
                        summary="Implementer returned repeated empty responses.",
                        protocol_recovered=True,
                        telemetry=make_telemetry(),
                    )

                episode.append(
                    Message(
                        role="assistant",
                        content=resp.content,
                        provider_state=resp.provider_state,
                    )
                )
                self._emit(
                    events,
                    EventKind.PROTOCOL_RECOVERY,
                    Phase.IMPLEMENTING,
                    {"reason": "implementer_stopped_without_control_tool"},
                )
                needs_review = bool(failed_calls) or (bool(plan.steps) and tool_calls_count == 0)
                return ImplementerReport(
                    status=ImplementerStatus.NEEDS_REVIEW if needs_review else ImplementerStatus.COMPLETED,
                    summary=text,
                    protocol_recovered=True,
                    telemetry=make_telemetry(),
                )

            episode.append(
                Message(
                    role="assistant",
                    content=resp.content,
                    tool_calls=resp.tool_calls,
                    provider_state=resp.provider_state,
                )
            )

            report: ImplementerReport | None = None
            for tc in resp.tool_calls:
                if tc.name == "complete_plan":
                    if tc.parse_error:
                        self._emit(
                            events,
                            EventKind.PROTOCOL_RECOVERY,
                            Phase.IMPLEMENTING,
                            {"tool": "complete_plan", "reason": "malformed_tool_arguments", "error": tc.parse_error},
                        )
                        episode.append(
                            Message(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                content=f"Invalid `complete_plan` JSON arguments: {tc.parse_error}",
                                is_error=True,
                            )
                        )
                        continue
                    summary = str(tc.arguments.get("summary") or "").strip()
                    if not summary:
                        episode.append(
                            Message(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                content="`complete_plan` requires a non-empty `summary`.",
                                is_error=True,
                            )
                        )
                        continue
                    episode.append(
                        Message(
                            role="tool",
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                            content="Plan completion recorded.",
                        )
                    )
                    if report is None:
                        report = ImplementerReport(
                            status=ImplementerStatus.COMPLETED,
                            summary=summary,
                            changes_made=_to_str_tuple(tc.arguments.get("changes_made")),
                            verification_summary=str(
                                tc.arguments.get("verification_summary") or ""
                            ).strip(),
                            telemetry=make_telemetry(),
                        )
                    continue

                if tc.name == "request_planner_review":
                    if tc.parse_error:
                        self._emit(
                            events,
                            EventKind.PROTOCOL_RECOVERY,
                            Phase.IMPLEMENTING,
                            {
                                "tool": "request_planner_review",
                                "reason": "malformed_tool_arguments",
                                "error": tc.parse_error,
                            },
                        )
                        episode.append(
                            Message(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                content=f"Invalid `request_planner_review` JSON arguments: {tc.parse_error}",
                                is_error=True,
                            )
                        )
                        continue
                    summary = str(tc.arguments.get("summary") or "").strip()
                    if not summary:
                        episode.append(
                            Message(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                content="`request_planner_review` requires a non-empty `summary`.",
                                is_error=True,
                            )
                        )
                        continue
                    raw_status = str(tc.arguments.get("status") or "needs_review").lower()
                    status_map = {
                        "needs_review": ImplementerStatus.NEEDS_REVIEW,
                        "blocked": ImplementerStatus.BLOCKED,
                        "failed": ImplementerStatus.FAILED,
                    }
                    status = status_map.get(raw_status, ImplementerStatus.NEEDS_REVIEW)
                    episode.append(
                        Message(
                            role="tool",
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                            content="Escalated to planner.",
                        )
                    )
                    if report is None:
                        raw_trigger = tc.arguments.get("trigger_hit")
                        trigger_hit = str(raw_trigger).strip() if raw_trigger else None
                        report = ImplementerReport(
                            status=status,
                            summary=summary,
                            changes_made=_to_str_tuple(tc.arguments.get("changes_made")),
                            verification_summary=str(
                                tc.arguments.get("verification_summary") or ""
                            ).strip(),
                            open_questions=_to_str_tuple(tc.arguments.get("open_questions")),
                            trigger_hit=trigger_hit or None,
                            telemetry=make_telemetry(),
                        )
                    continue

                if tc.name in ("submit_plan", "accept_implementation", "request_user_input"):
                    self._emit(
                        events,
                        EventKind.TOOL_BLOCKED,
                        Phase.IMPLEMENTING,
                        {"tool": tc.name, "reason": "planner_only_tool"},
                    )
                    episode.append(
                        Message(
                            role="tool",
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                            content=f"Tool '{tc.name}' belongs to the Planner role.",
                            is_error=True,
                        )
                    )
                    continue

                tool_calls_count += 1
                result, raw_len = self._execute_workspace_tool(
                    phase=Phase.IMPLEMENTING,
                    tc=tc,
                    allow_mutating=True,
                    events=events,
                )
                episode.raw_tool_chars += raw_len
                tool_def = self.tools.get(tc.name)
                if tool_def is not None:
                    if tool_def.read_only:
                        read_only_calls.append(tc.name)
                    else:
                        mutating_calls.append(tc.name)
                if result.is_error:
                    failed_calls.append(tc.name)
                episode.append(
                    Message(
                        role="tool",
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        content=result.output,
                        is_error=result.is_error,
                    )
                )

            if report is not None:
                # Re-snapshot telemetry after all sibling tools in the same batch ran.
                return ImplementerReport(
                    status=report.status,
                    summary=report.summary,
                    changes_made=report.changes_made,
                    verification_summary=report.verification_summary,
                    open_questions=report.open_questions,
                    trigger_hit=report.trigger_hit,
                    protocol_recovered=report.protocol_recovered,
                    telemetry=make_telemetry(),
                )

        return ImplementerReport(
            status=ImplementerStatus.BUDGET_EXHAUSTED,
            summary=f"Implementer reached step limit ({self.config.max_implementer_steps}).",
            telemetry=make_telemetry(),
        )

    def _answer_open_calls(self) -> None:
        """Give every unanswered tool call in the planner lane a result.

        Providers refuse a history in which a call has none, so one turn that was interrupted
        between the plan and its report would make every later turn of the session fail.
        """
        messages = self.planner_lane.messages
        answered: set[str | None] = set()
        for msg in reversed(messages):
            if msg.role == "tool":
                answered.add(msg.tool_call_id)
                continue
            for tc in msg.tool_calls:
                if tc.id not in answered:
                    self.planner_lane.append(
                        Message(
                            role="tool",
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                            content=(
                                "This call was interrupted before it reported back. "
                                "Part of the work may have been done; check the workspace."
                            ),
                            is_error=True,
                        )
                    )
            break

    def run_turn(self, user_message: str) -> TurnResult:
        if not user_message.strip():
            raise ValueError("user_message must not be empty.")
        try:
            return self._run_turn(user_message)
        except BaseException:
            self._answer_open_calls()
            raise

    def _run_turn(self, user_message: str) -> TurnResult:
        events: list[OrchestratorEvent] = []
        turn_usage = UsageLedger()
        plans: list[PlanPacket] = []
        reports: list[ImplementerReport] = []

        self.planner_lane.append(Message(role="user", content=user_message))

        try:
            decision = self._planner_loop(
                phase=Phase.PLANNING,
                allow_submit_plan=True,
                events=events,
                turn_usage=turn_usage,
            )
        except ProviderError as err:
            self._emit(
                events,
                EventKind.PROVIDER_ERROR,
                Phase.PLANNING,
                {
                    "provider": err.provider,
                    "status_code": err.status_code,
                    "retryable": err.retryable,
                    "message": err.message,
                },
            )
            msg = f"Planner provider error ({err.provider}): {err.message}"
            self._emit(
                events,
                EventKind.TURN_COMPLETE,
                Phase.PLANNING,
                {"status": OrchestrationStatus.FAILED.value},
            )
            return TurnResult(
                status=OrchestrationStatus.FAILED,
                response=msg,
                events=events,
                usage=turn_usage,
                plans=plans,
                reports=reports,
            )

        if decision.kind != "plan":
            status_map = {
                "direct_response": OrchestrationStatus.SUCCEEDED,
                "user_input": OrchestrationStatus.NEEDS_USER_INPUT,
                "limit_reached": OrchestrationStatus.LIMIT_REACHED,
                "failed": OrchestrationStatus.FAILED,
            }
            status = status_map[decision.kind]
            self._emit(
                events,
                EventKind.TURN_COMPLETE,
                Phase.PLANNING,
                {"status": status.value},
            )
            return TurnResult(
                status=status,
                response=decision.response,
                events=events,
                usage=turn_usage,
                plans=plans,
                reports=reports,
            )

        active_episode: ImplementerEpisode | None = None
        plan = decision.plan
        submit_plan_call_id = decision.submit_plan_call_id
        assert plan is not None and submit_plan_call_id is not None

        for review_round in range(self.config.max_review_rounds + 1):
            plans.append(plan)
            if (
                active_episode is not None
                and plan.resume_mode == ResumeMode.CONTINUE
                and active_episode.can_continue(
                    self.implementer_spec, self.config.max_episode_tokens
                )
            ):
                active_episode.append_continuation(plan)
                effective_resume = ResumeMode.CONTINUE
            else:
                active_episode = ImplementerEpisode.start_fresh(
                    system_prompt=self.implementer_system_prompt,
                    spec=self.implementer_spec,
                    plan=plan,
                )
                effective_resume = ResumeMode.FRESH

            self.usage.handoffs_to_implementer += 1
            turn_usage.handoffs_to_implementer += 1
            self._emit(
                events,
                EventKind.HANDOFF_TO_IMPLEMENTER,
                Phase.IMPLEMENTING,
                {
                    "goal": plan.goal,
                    "steps": len(plan.steps),
                    "requested_resume_mode": plan.resume_mode.value,
                    "effective_resume_mode": effective_resume.value,
                    "episode_messages": len(active_episode.messages),
                },
            )

            raw_chars_before = active_episode.raw_tool_chars
            report = self._implementer_loop(plan, active_episode, events, turn_usage)
            reports.append(report)
            episode_new_raw_chars = active_episode.raw_tool_chars - raw_chars_before

            review_budget_remaining = self.config.max_review_rounds - review_round
            report_text = render_implementer_report(
                report,
                review_budget_remaining=review_budget_remaining,
            )
            omitted_from_planner = max(0, episode_new_raw_chars - len(report_text))
            self.usage.implementer_raw_chars_omitted += omitted_from_planner
            turn_usage.implementer_raw_chars_omitted += omitted_from_planner
            self.usage.handoffs_to_planner += 1
            turn_usage.handoffs_to_planner += 1

            self.planner_lane.append(
                Message(
                    role="tool",
                    tool_call_id=submit_plan_call_id,
                    tool_name="submit_plan",
                    content=report_text,
                    is_error=(report.status == ImplementerStatus.FAILED),
                )
            )
            self._emit(
                events,
                EventKind.HANDOFF_TO_PLANNER,
                Phase.REVIEWING,
                {
                    "status": report.status.value,
                    "trigger_hit": report.trigger_hit,
                    "protocol_recovered": report.protocol_recovered,
                    "report_chars": len(report_text),
                    "raw_tool_chars": episode_new_raw_chars,
                    "raw_chars_omitted": omitted_from_planner,
                },
            )

            if not self._should_review(plan, report):
                self.planner_lane.append(Message(role="assistant", content=report.summary))
                self.planner_lane.mark_turn_anchor()
                self._emit(
                    events,
                    EventKind.TURN_COMPLETE,
                    Phase.IMPLEMENTING,
                    {"status": OrchestrationStatus.SUCCEEDED.value, "fast_path": True},
                )
                return TurnResult(
                    status=OrchestrationStatus.SUCCEEDED,
                    response=report.summary,
                    events=events,
                    usage=turn_usage,
                    plans=plans,
                    reports=reports,
                )

            try:
                review_decision = self._planner_loop(
                    phase=Phase.REVIEWING,
                    allow_submit_plan=(review_round < self.config.max_review_rounds),
                    events=events,
                    turn_usage=turn_usage,
                )
            except ProviderError as err:
                self._emit(
                    events,
                    EventKind.PROVIDER_ERROR,
                    Phase.REVIEWING,
                    {
                        "provider": err.provider,
                        "status_code": err.status_code,
                        "retryable": err.retryable,
                        "message": err.message,
                    },
                )
                msg = f"Planner provider error ({err.provider}): {err.message}"
                self._emit(
                    events,
                    EventKind.TURN_COMPLETE,
                    Phase.REVIEWING,
                    {"status": OrchestrationStatus.FAILED.value},
                )
                return TurnResult(
                    status=OrchestrationStatus.FAILED,
                    response=msg,
                    events=events,
                    usage=turn_usage,
                    plans=plans,
                    reports=reports,
                )

            if review_decision.kind == "plan":
                plan = review_decision.plan
                submit_plan_call_id = review_decision.submit_plan_call_id
                assert plan is not None and submit_plan_call_id is not None
                continue

            status_map = {
                "direct_response": OrchestrationStatus.SUCCEEDED,
                "user_input": OrchestrationStatus.NEEDS_USER_INPUT,
                "limit_reached": OrchestrationStatus.LIMIT_REACHED,
                "failed": OrchestrationStatus.FAILED,
            }
            status = status_map[review_decision.kind]
            self._emit(
                events,
                EventKind.TURN_COMPLETE,
                Phase.REVIEWING,
                {"status": status.value},
            )
            return TurnResult(
                status=status,
                response=review_decision.response,
                events=events,
                usage=turn_usage,
                plans=plans,
                reports=reports,
            )

        self._emit(
            events,
            EventKind.TURN_COMPLETE,
            Phase.REVIEWING,
            {"status": OrchestrationStatus.LIMIT_REACHED.value},
        )
        return TurnResult(
            status=OrchestrationStatus.LIMIT_REACHED,
            response="Maximum review rounds reached without concluding.",
            events=events,
            usage=turn_usage,
            plans=plans,
            reports=reports,
        )
