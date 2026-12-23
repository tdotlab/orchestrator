"""Integration bridge between ``orchestrator`` and an isolated Hermes Agent checkout.

This module intentionally lives outside ``orchestrator/`` so the core orchestrator stays
zero-dependency and runtime-agnostic. All Hermes imports happen lazily after binding an
explicit ``HERMES_HOME`` so we never accidentally touch the host user's ``~/.hermes``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import json
import os
from pathlib import Path
import shlex
import sys
import uuid
from typing import Any, Callable, Iterable, Mapping

from orchestrator.engine import Orchestrator
from orchestrator.providers import (
    DEFAULT_TIMEOUT_S,
    AnthropicMessagesAdapter,
    CompletionRequest,
    CompletionResponse,
    ModelAdapter,
    OpenAICompatibleAdapter,
    ProviderError,
)
from orchestrator.types import (
    ModelSpec,
    OrchestratorConfig,
    OrchestratorEvent,
    ReasoningEffort,
    ReviewPolicy,
    ToolCall,
    ToolDef,
    ToolExecutionResult,
    UsageStats,
)


# Tools intercepted directly by Hermes's native AIAgent loop rather than tools.calls.
_HERMES_INTERNAL_LOOP_TOOLS = frozenset({
    "todo",
    "todo_list",
    "memory",
    "session_search",
    "delegate_task",
    "clarify",
})

# Read-only Hermes tools used for PlanPacket toolset visibility and telemetry.
_HERMES_READ_ONLY_TOOLS = frozenset({
    "read_file",
    "search_files",
    "tool_search",
    "tool_describe",
    "web_search",
    "web_extract",
})

_EFFORT_MAP: dict[str, ReasoningEffort] = {
    "none": ReasoningEffort.NONE,
    "minimal": ReasoningEffort.LOW,
    "low": ReasoningEffort.LOW,
    "medium": ReasoningEffort.MEDIUM,
    "med": ReasoningEffort.MEDIUM,
    "high": ReasoningEffort.HIGH,
    "max": ReasoningEffort.MAX,
    "xhigh": ReasoningEffort.MAX,
}

_REVIEW_POLICY_MAP: dict[str, ReviewPolicy] = {
    "on_escalation": ReviewPolicy.ON_ESCALATION,
    "never": ReviewPolicy.ON_ESCALATION,
    "smart": ReviewPolicy.SMART,
    "always": ReviewPolicy.ALWAYS,
}


# Where Hermes keeps its tool dispatcher: newer releases, then releases up to 0.19.
_HERMES_DISPATCHERS = (Path("tools") / "calls.py", Path("model_tools.py"))


def _looks_like_hermes(root: Path) -> bool:
    return any((root / marker).is_file() for marker in _HERMES_DISPATCHERS)


def _hermes_function(name: str, *modules: str) -> Callable[..., Any]:
    """Import ``name`` from the first of ``modules`` this Hermes release has."""
    missing: ModuleNotFoundError | None = None
    for module in modules:
        try:
            return getattr(importlib.import_module(module), name)
        except ModuleNotFoundError as exc:
            if exc.name not in (module, module.split(".")[0]):
                raise  # The module is there; something it needs is not installed.
            missing = exc
    raise RuntimeError(f"This Hermes release has no {name} in {' or '.join(modules)}") from missing


def _as_list(value: Any) -> list[str]:
    """Read a config value that may be a YAML list or one comma-separated string."""
    items = value.split(",") if isinstance(value, str) else (value or [])
    return [str(item).strip() for item in items if str(item).strip()]


def require_command_approval() -> None:
    """Have Hermes ask before it runs a command it considers dangerous.

    Hermes only asks when it knows a person is at the terminal; from a plain Python process it
    approves everything. Its own ``approvals`` settings still decide what counts, and with no one
    there to answer (input piped in or closed) the command is refused.
    """
    contexts = ("HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_CRON_SESSION")
    if not any(os.environ.get(name) for name in contexts):
        os.environ["HERMES_INTERACTIVE"] = "1"


@dataclass(frozen=True)
class HermesCheckout:
    """Validated paths for an isolated Hermes Agent checkout and data home."""

    hermes_root: Path
    hermes_home: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "hermes_root", Path(self.hermes_root).resolve())
        object.__setattr__(self, "hermes_home", Path(self.hermes_home).resolve())

    @classmethod
    def discover(cls, root: str | Path | None = None, home: str | Path | None = None, *, allow_default_home: bool = False) -> "HermesCheckout":
        """Resolve explicit options, environment, then common Hermes locations."""
        root = root or os.environ.get("HERMES_AGENT_ROOT")
        home = home or os.environ.get("HERMES_HOME") or Path.home() / ".hermes"
        if root is None:
            candidates = [Path.home() / ".hermes" / "hermes-agent", Path.home() / "hermes-agent"]
            root = next((p for p in candidates if _looks_like_hermes(p)), None)
        if root is None:
            raise FileNotFoundError("Hermes checkout not found; set HERMES_AGENT_ROOT or pass --hermes-root")
        return cls.from_paths(root, home, allow_default_home=allow_default_home)

    @classmethod
    def from_paths(
        cls,
        hermes_root: str | Path,
        hermes_home: str | Path,
        *,
        allow_default_home: bool = False,
    ) -> "HermesCheckout":
        root = Path(hermes_root).resolve()
        home = Path(hermes_home).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Hermes root directory not found: {root}")
        if not _looks_like_hermes(root):
            raise FileNotFoundError(f"Directory does not look like a Hermes checkout: {root}")
        default_home = (Path.home() / ".hermes").resolve()
        if home == default_home and not allow_default_home:
            raise ValueError(
                f"Refusing to bind host default HERMES_HOME ({default_home}) without allow_default_home=True."
            )
        if not home.exists():
            raise FileNotFoundError(f"Hermes home directory not found: {home}")
        return cls(hermes_root=root, hermes_home=home)

    def activate(self, *, load_dotenv: bool = True) -> None:
        """Bind ``HERMES_HOME`` and ``sys.path`` for this checkout (idempotent)."""
        os.environ["HERMES_HOME"] = str(self.hermes_home)
        os.environ.setdefault("HERMES_QUIET", "1")
        root_str = str(self.hermes_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

        # Keep Hermes's cached module-level _hermes_home aligned if imported after switch.
        if load_dotenv and (self.hermes_home / ".env").is_file():
            from hermes_cli.env_loader import load_hermes_dotenv

            load_hermes_dotenv(hermes_home=self.hermes_home)


def parse_reasoning_effort(raw: str | ReasoningEffort | None, default: ReasoningEffort = ReasoningEffort.MEDIUM) -> ReasoningEffort:
    if isinstance(raw, ReasoningEffort):
        return raw
    if not raw:
        return default
    key = str(raw).strip().lower()
    if key not in _EFFORT_MAP:
        raise ValueError(f"Unsupported reasoning effort '{raw}'. Expected one of: none, low, medium, high, max.")
    return _EFFORT_MAP[key]


def parse_review_policy(raw: str | ReviewPolicy | None, default: ReviewPolicy = ReviewPolicy.SMART) -> ReviewPolicy:
    if isinstance(raw, ReviewPolicy):
        return raw
    if not raw:
        return default
    key = str(raw).strip().lower()
    if key not in _REVIEW_POLICY_MAP:
        raise ValueError(f"Unsupported review policy '{raw}'. Expected one of: on_escalation, smart, always.")
    return _REVIEW_POLICY_MAP[key]


def schema_to_tool_def(schema: Mapping[str, Any]) -> ToolDef | None:
    """Convert one OpenAI-style Hermes tool schema dict into ``ToolDef``."""
    fn = schema.get("function") if isinstance(schema, Mapping) else None
    if not isinstance(fn, Mapping):
        return None
    name = str(fn.get("name") or "").strip()
    if not name:
        return None
    description = str(fn.get("description") or f"Hermes tool '{name}'")
    params = fn.get("parameters")
    if not isinstance(params, Mapping):
        params = {"type": "object", "properties": {}}
    return ToolDef(
        name=name,
        description=description,
        parameters=dict(params),
        read_only=name in _HERMES_READ_ONLY_TOOLS,
    )


def detect_hermes_tool_error(output: Any) -> bool:
    """Infer whether a raw Hermes tool output represents an error/failure."""
    if output is None:
        return False
    text = output if isinstance(output, str) else json.dumps(output, default=str)
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.startswith(("Error:", "ERROR:", "[error")):
        return True
    try:
        parsed = json.loads(stripped)
    except (json.JSONDecodeError, TypeError):
        return False
    if not isinstance(parsed, dict):
        return False
    if parsed.get("error"):
        return True
    if parsed.get("ok") is False or parsed.get("success") is False:
        return True
    for code_key in ("exit_code", "returncode", "status_code"):
        if code_key in parsed and parsed[code_key] is not None:
            try:
                if int(parsed[code_key]) != 0:
                    return True
            except (TypeError, ValueError):
                pass
    return False


class HermesToolRuntime:
    """Expose Hermes Agent's registered tools and Docker/local execution to ``Orchestrator``."""

    def __init__(
        self,
        checkout: HermesCheckout,
        *,
        enabled_toolsets: list[str] | None = None,
        disabled_toolsets: list[str] | None = None,
        task_id: str | None = None,
        session_id: str | None = None,
        include_bridge_tools: bool = False,
        cleanup_on_close: bool = False,
        handle_call_fn: Callable[..., str] | None = None,
        schemas_fn: Callable[..., list[dict[str, Any]]] | None = None,
    ) -> None:
        self.checkout = checkout
        self.enabled_toolsets = list(enabled_toolsets) if enabled_toolsets is not None else ["file", "terminal"]
        self.disabled_toolsets = list(disabled_toolsets) if disabled_toolsets is not None else None
        # Keep default task_id="default" unless caller overrides, matching Hermes's persistent sandbox key.
        self.task_id = task_id or "default"
        self.session_id = session_id or f"orch-{uuid.uuid4().hex[:8]}"
        self.include_bridge_tools = include_bridge_tools
        self.cleanup_on_close = cleanup_on_close

        self.checkout.activate()
        if schemas_fn is None:
            schemas_fn = _hermes_function("get_tool_definitions", "tools.schemas", "model_tools")
        if handle_call_fn is None:
            handle_call_fn = _hermes_function("handle_function_call", "tools.calls", "model_tools")
        self._handle_call_fn = handle_call_fn
        self.results: list[ToolExecutionResult] = []
        self.record_results = False

        raw_schemas = schemas_fn(
            enabled_toolsets=self.enabled_toolsets,
            disabled_toolsets=self.disabled_toolsets,
            quiet_mode=True,
        )
        excluded = set(_HERMES_INTERNAL_LOOP_TOOLS)
        if not include_bridge_tools:
            excluded.update({"tool_search", "tool_describe", "tool_call"})

        tools: list[ToolDef] = []
        for schema in raw_schemas or ():
            td = schema_to_tool_def(schema)
            if td is None or td.name in excluded:
                continue
            tools.append(td)
        self.tools: tuple[ToolDef, ...] = tuple(tools)
        self.tool_names: tuple[str, ...] = tuple(t.name for t in self.tools)

    def execute(self, name: str, arguments: dict[str, Any]) -> ToolExecutionResult:
        """Invoke one Hermes tool synchronously and normalize its result."""
        call_id = f"hermes_{uuid.uuid4().hex[:12]}"
        try:
            if name not in self.tool_names:
                raise ValueError(f"Tool {name!r} is not enabled for this runtime")
            raw = self._handle_call_fn(
                name,
                dict(arguments or {}),
                task_id=self.task_id,
                tool_call_id=call_id,
                session_id=self.session_id,
                enabled_toolsets=self.enabled_toolsets,
                disabled_toolsets=self.disabled_toolsets,
            )
            output = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
            is_err = detect_hermes_tool_error(output)
        except Exception as exc:
            output = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
            is_err = True
        result = ToolExecutionResult(
            call_id="",
            name=name,
            output=output,
            is_error=is_err,
        )
        if self.record_results:
            self.results.append(result)
        return result

    def close(self) -> None:
        if not self.cleanup_on_close:
            return
        try:
            cleanup_vm = _hermes_function(
                "cleanup_vm", "terminal_backends.lifecycle", "tools.terminal_tool"
            )
            cleanup_vm(self.task_id)
        except Exception:
            pass


@dataclass(frozen=True)
class RoleRuntimeStatus:
    """Resolved model + provider readiness for one orchestrator role (no raw secrets)."""

    role: str
    spec: ModelSpec
    api_mode: str = ""
    base_url: str = ""
    source: str = ""
    ready: bool = False
    is_local_bridge: bool = False
    error: str = ""
    login_hint: str = ""
    _api_key: Any = field(default="", repr=False, compare=False)


class _HermesResolvedEndpointAdapter:
    """Adapts a Hermes ``resolve_runtime_provider`` result to ``ModelAdapter``."""

    def __init__(self, status: RoleRuntimeStatus, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.status = status
        self.timeout_s = timeout_s

    def _resolve_key(self) -> str:
        key = self.status._api_key
        if callable(key):
            key = key()
        return str(key or "")

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        if not self.status.ready:
            raise ProviderError(
                provider=request.spec.provider,
                message=self.status.error or f"{self.status.role} provider is not authenticated. {self.status.login_hint}",
                retryable=False,
            )
        api_key = self._resolve_key()
        api_mode = self.status.api_mode or "chat_completions"
        if api_mode == "anthropic_messages":
            adapter = AnthropicMessagesAdapter(
                api_key=api_key,
                base_url=self.status.base_url or "https://api.anthropic.com",
                timeout_s=self.timeout_s,
            )
            return adapter.complete(request)
        if api_mode in {"chat_completions", ""}:
            extra_headers: dict[str, str] = {}
            if "openrouter.ai" in (self.status.base_url or "").lower():
                extra_headers["HTTP-Referer"] = "https://github.com/NousResearch/hermes-agent"
                extra_headers["X-Title"] = "HermesOrchestrator"
            adapter = OpenAICompatibleAdapter(
                api_key=api_key,
                base_url=self.status.base_url or "https://api.openai.com/v1",
                provider_name=request.spec.provider,
                timeout_s=self.timeout_s,
                extra_headers=extra_headers,
            )
            return adapter.complete(request)
        raise ProviderError(
            provider=request.spec.provider,
            message=(
                f"Hermes resolved api_mode='{api_mode}' for provider '{request.spec.provider}', "
                "which is not yet supported by direct HTTP adapters (supported: chat_completions, anthropic_messages)."
            ),
            retryable=False,
        )


class HermesProviderRouter:
    """Route ``CompletionRequest``s by ``(provider, model)`` with fallback to provider name."""

    def __init__(
        self,
        *,
        by_pair: Mapping[tuple[str, str], ModelAdapter] | None = None,
        by_provider: Mapping[str, ModelAdapter] | None = None,
    ) -> None:
        self._by_pair = dict(by_pair or {})
        self._by_provider = dict(by_provider or {})

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        pair_key = (request.spec.provider, request.spec.model)
        adapter = self._by_pair.get(pair_key) or self._by_provider.get(request.spec.provider)
        if adapter is None:
            raise ProviderError(
                provider=request.spec.provider,
                message=f"No Hermes adapter registered for {request.spec.provider}/{request.spec.model}.",
                retryable=False,
            )
        return adapter.complete(request)


def _infer_provider_and_model(
    cfg_section: Mapping[str, Any],
    fallback_model_cfg: Mapping[str, Any],
    default_model: str,
) -> tuple[str, str]:
    provider = str(cfg_section.get("provider") or fallback_model_cfg.get("provider") or "auto").strip() or "auto"
    model = str(cfg_section.get("model") or fallback_model_cfg.get("default") or fallback_model_cfg.get("model") or default_model).strip()
    return provider, model


def load_orchestrator_config_from_hermes(checkout: HermesCheckout) -> dict[str, Any]:
    """Read Hermes's ``config.yaml`` plus optional ``orchestrator:`` section cleanly."""
    checkout.activate()
    from hermes_cli.config import load_config

    full_cfg = load_config() or {}
    orch_cfg = full_cfg.get("orchestrator") if isinstance(full_cfg.get("orchestrator"), Mapping) else {}
    model_cfg = full_cfg.get("model") if isinstance(full_cfg.get("model"), Mapping) else {}
    platform_toolsets = (
        full_cfg.get("platform_toolsets") if isinstance(full_cfg.get("platform_toolsets"), Mapping) else {}
    )
    default_toolsets = _as_list(platform_toolsets.get("cli")) or ["file", "terminal"]

    planner_raw = orch_cfg.get("planner") if isinstance(orch_cfg.get("planner"), Mapping) else {}
    implementer_raw = orch_cfg.get("implementer") if isinstance(orch_cfg.get("implementer"), Mapping) else {}

    planner_provider, planner_model = _infer_provider_and_model(planner_raw, model_cfg, "copilot-desktop")
    implementer_provider, implementer_model = _infer_provider_and_model(implementer_raw, model_cfg, planner_model)

    planner_spec = ModelSpec(
        provider=planner_provider,
        model=planner_model,
        reasoning_effort=parse_reasoning_effort(planner_raw.get("reasoning_effort"), ReasoningEffort.HIGH),
        max_output_tokens=int(planner_raw.get("max_output_tokens") or 4096),
    )
    implementer_spec = ModelSpec(
        provider=implementer_provider,
        model=implementer_model,
        reasoning_effort=parse_reasoning_effort(implementer_raw.get("reasoning_effort"), ReasoningEffort.MEDIUM),
        max_output_tokens=int(implementer_raw.get("max_output_tokens") or 4096),
    )
    config = OrchestratorConfig(
        review_policy=parse_review_policy(orch_cfg.get("review_policy"), ReviewPolicy.SMART),
        max_planner_steps=int(orch_cfg.get("max_planner_steps") or 8),
        max_implementer_steps=int(orch_cfg.get("max_implementer_steps") or 15),
        max_review_rounds=int(orch_cfg["max_review_rounds"]) if orch_cfg.get("max_review_rounds") is not None else 3,
        max_tool_output_chars=int(orch_cfg.get("max_tool_output_chars") or 12000),
        max_episode_tokens=int(orch_cfg.get("max_episode_tokens") or 24000),
        max_retries=int(orch_cfg["max_retries"]) if "max_retries" in orch_cfg else 3,
        retry_base_delay_s=float(orch_cfg["retry_base_delay_s"]) if "retry_base_delay_s" in orch_cfg else 1.0,
        retry_max_delay_s=float(orch_cfg["retry_max_delay_s"]) if "retry_max_delay_s" in orch_cfg else 20.0,
    )
    toolsets = _as_list(orch_cfg.get("toolsets")) or default_toolsets
    terminal_cfg = full_cfg.get("terminal") if isinstance(full_cfg.get("terminal"), Mapping) else {}
    return {
        "full_config": full_cfg,
        "planner_spec": planner_spec,
        "implementer_spec": implementer_spec,
        "orchestrator_config": config,
        "toolsets": toolsets,
        "terminal_backend": str(terminal_cfg.get("backend") or "local"),
    }


def resolve_hermes_role_runtime(
    checkout: HermesCheckout,
    *,
    role: str,
    spec: ModelSpec,
    explicit_base_url: str | None = None,
    runtime_resolver: Callable[..., dict[str, Any]] | None = None,
) -> RoleRuntimeStatus:
    """Resolve credentials & endpoint for one role using Hermes's provider ladder."""
    checkout.activate()
    if runtime_resolver is None:
        from hermes_cli.runtime_provider import resolve_runtime_provider

        runtime_resolver = resolve_runtime_provider

    requested = None if spec.provider in ("", "auto") else spec.provider
    try:
        rt = runtime_resolver(
            requested=requested,
            explicit_base_url=explicit_base_url,
            target_model=spec.model,
        )
    except Exception as exc:
        return RoleRuntimeStatus(
            role=role,
            spec=spec,
            ready=False,
            error=str(exc),
            login_hint="Run Start-Hermes.ps1 login (with HERMES_HOME/HERMES_RUNTIME_DIR isolated) or add keys to home/.env.",
        )

    resolved_provider = str(rt.get("provider") or spec.provider or "unknown")
    base_url = str(rt.get("base_url") or "")
    api_mode = str(rt.get("api_mode") or "")
    source = str(rt.get("source") or "")
    auth_error = rt.get("auth_error")
    api_key = rt.get("api_key", "")
    is_local_bridge = "127.0.0.1:18765" in base_url or "localhost:18765" in base_url

    updated_spec = ModelSpec(
        provider=resolved_provider,
        model=spec.model,
        reasoning_effort=spec.reasoning_effort,
        temperature=spec.temperature,
        max_output_tokens=spec.max_output_tokens,
    )

    if auth_error is not None:
        return RoleRuntimeStatus(
            role=role,
            spec=updated_spec,
            api_mode=api_mode,
            base_url=base_url,
            source=source,
            ready=False,
            is_local_bridge=is_local_bridge,
            error=str(auth_error),
            login_hint="Connect a provider via Hermes login or home/.env in this isolated home.",
        )

    if api_mode not in {"", "chat_completions", "anthropic_messages"}:
        return RoleRuntimeStatus(role=role, spec=updated_spec, api_mode=api_mode,
                                 base_url=base_url, source=source, ready=False,
                                 error=f"Unsupported Hermes API mode: {api_mode}")

    has_key = callable(api_key) or bool(str(api_key or "").strip())
    if is_local_bridge and spec.model == "copilot-desktop":
        return RoleRuntimeStatus(
            role=role,
            spec=updated_spec,
            api_mode=api_mode,
            base_url=base_url,
            source=source,
            ready=False,
            is_local_bridge=True,
            error=(
                "Configured with placeholder local Copilot bridge (127.0.0.1:18765/v1, model=copilot-desktop); "
                "no live cloud provider connected yet."
            ),
            login_hint="Run isolated Hermes login or configure planner/implementer models & keys in home/config.yaml / home/.env.",
            _api_key=api_key,
        )

    if not has_key:
        return RoleRuntimeStatus(
            role=role,
            spec=updated_spec,
            api_mode=api_mode,
            base_url=base_url,
            source=source,
            ready=False,
            is_local_bridge=is_local_bridge,
            error=f"No API key or OAuth token available for provider '{resolved_provider}'.",
            login_hint=f"Log into '{resolved_provider}' inside {checkout.hermes_home}.",
        )

    return RoleRuntimeStatus(
        role=role,
        spec=updated_spec,
        api_mode=api_mode,
        base_url=base_url,
        source=source,
        ready=True,
        is_local_bridge=is_local_bridge,
        _api_key=api_key,
    )


class DryRunScriptedAdapter:
    """Offline model driver that drives REAL Hermes tools against the Docker/local workspace.

    Models are simulated deterministically (zero network/API calls), while all tool discovery,
    tool execution (``write_file``, ``terminal``, ``patch``, ``read_file``), Docker sandbox
    execution, handoffs, failure recovery, and accounting run for real.
    """

    def __init__(self, workdir: str = "/workspace/_orch_dry_run") -> None:
        self.workdir = workdir.rstrip("/")
        self._planner_calls = 0
        self._implementer_calls = 0

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        tool_names = {t.name for t in request.tools}
        is_planner = "submit_plan" in tool_names
        prompt_tokens = sum(len(m.content) for m in request.messages) // 4 + len(request.system_prompt) // 4
        if is_planner:
            return self._planner_step(request, prompt_tokens)
        return self._implementer_step(request, prompt_tokens)

    def _planner_step(self, request: CompletionRequest, prompt_tokens: int) -> CompletionResponse:
        self._planner_calls += 1
        app_path = f"{self.workdir}/calc.py"
        test_path = f"{self.workdir}/test_calc.py"
        if self._planner_calls == 1:
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="dry_plan_1",
                        name="submit_plan",
                        arguments={
                            "goal": f"Create calc.py and failing/passing unittest under {self.workdir}",
                            "context_summary": (
                                f"Hermes sandbox workspace is active. Write {app_path} with add(a, b) "
                                f"and {test_path}, then verify using terminal inside the sandbox."
                            ),
                            "steps": [
                                f"Write {app_path} and {test_path} using write_file",
                                f"Run python3 -m unittest discover -s {self.workdir} -v via terminal",
                            ],
                            "verification": [f"python3 -m unittest discover -s {self.workdir} -v exits 0"],
                            "replan_triggers": ["If add() tests fail, escalate to planner for a targeted patch"],
                            "require_review": False,
                            "resume_mode": "fresh",
                        },
                    ),
                ),
                usage=UsageStats(input_tokens=prompt_tokens, output_tokens=110, cached_input_tokens=0, reasoning_tokens=180),
                stop_reason="tool_use",
            )
        if self._planner_calls == 2:
            # Woken automatically by ReviewPolicy.SMART or escalation after failing test command.
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="dry_plan_2",
                        name="submit_plan",
                        arguments={
                            "goal": f"Fix add(a, b) bug in {app_path} and re-verify",
                            "context_summary": (
                                "Round 1 test run failed because add(a, b) returned a - b instead of a + b."
                            ),
                            "steps": [
                                f"Patch {app_path} using patch so add(a, b) returns a + b",
                                f"Read {app_path} via read_file to confirm the change",
                                f"Re-run python3 -m unittest discover -s {self.workdir} -v via terminal",
                            ],
                            "verification": ["unittest exits 0 with OK"],
                            "require_review": True,
                            "resume_mode": "continue",
                        },
                    ),
                ),
                usage=UsageStats(
                    input_tokens=prompt_tokens,
                    output_tokens=95,
                    cached_input_tokens=int(prompt_tokens * 0.7),
                    reasoning_tokens=120,
                ),
                stop_reason="tool_use",
            )
        return CompletionResponse(
            tool_calls=(
                ToolCall(
                    id="dry_accept",
                    name="accept_implementation",
                    arguments={
                        "final_response": (
                            f"Verified Hermes + Orchestrator dry-run in {self.workdir}: "
                            "real write_file, terminal failure detection, planner escalation, "
                            "patch fix, read_file, and passing unittest inside Hermes sandbox."
                        )
                    },
                ),
            ),
            usage=UsageStats(
                input_tokens=prompt_tokens,
                output_tokens=60,
                cached_input_tokens=int(prompt_tokens * 0.75),
                reasoning_tokens=60,
            ),
            stop_reason="tool_use",
        )

    def _implementer_step(self, request: CompletionRequest, prompt_tokens: int) -> CompletionResponse:
        self._implementer_calls += 1
        app_path = f"{self.workdir}/calc.py"
        test_path = f"{self.workdir}/test_calc.py"
        cached = int(prompt_tokens * 0.65) if self._implementer_calls > 1 else 0

        if self._implementer_calls == 1:
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="dry_imp_1",
                        name="write_file",
                        arguments={"path": app_path, "content": "def add(a: int, b: int) -> int:\n    return a - b\n"},
                    ),
                ),
                usage=UsageStats(input_tokens=prompt_tokens, output_tokens=45, cached_input_tokens=cached),
                stop_reason="tool_use",
            )
        if self._implementer_calls == 2:
            test_code = (
                "import unittest\n"
                "from calc import add\n\n\n"
                "class TestCalc(unittest.TestCase):\n"
                "    def test_add(self):\n"
                "        self.assertEqual(add(2, 3), 5)\n"
            )
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="dry_imp_2",
                        name="write_file",
                        arguments={"path": test_path, "content": test_code},
                    ),
                ),
                usage=UsageStats(input_tokens=prompt_tokens, output_tokens=55, cached_input_tokens=cached),
                stop_reason="tool_use",
            )
        if self._implementer_calls == 3:
            # -B: the patch below keeps the file the same size, and within the same second Python
            # would trust the cached bytecode and test the old code again.
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="dry_imp_3",
                        name="terminal",
                        arguments={"command": f"python3 -B -m unittest discover -s {shlex.quote(self.workdir)} -v"},
                    ),
                ),
                usage=UsageStats(input_tokens=prompt_tokens, output_tokens=40, cached_input_tokens=cached),
                stop_reason="tool_use",
            )
        if self._implementer_calls == 4:
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="dry_imp_4",
                        name="request_planner_review",
                        arguments={
                            "reason": "unittest failed on add(2, 3) != 5",
                            "summary": f"Wrote {app_path} and {test_path}; unittest exited non-zero.",
                            "changes_made": [app_path, test_path],
                            "open_questions": ["Should add(a, b) be patched to return a + b?"],
                        },
                    ),
                ),
                usage=UsageStats(input_tokens=prompt_tokens, output_tokens=60, cached_input_tokens=cached),
                stop_reason="tool_use",
            )
        if self._implementer_calls == 5:
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="dry_imp_5",
                        name="patch",
                        arguments={
                            "path": app_path,
                            "old_string": "    return a - b",
                            "new_string": "    return a + b",
                        },
                    ),
                ),
                usage=UsageStats(input_tokens=prompt_tokens, output_tokens=45, cached_input_tokens=cached),
                stop_reason="tool_use",
            )
        if self._implementer_calls == 6:
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="dry_imp_6",
                        name="read_file",
                        arguments={"path": app_path},
                    ),
                ),
                usage=UsageStats(input_tokens=prompt_tokens, output_tokens=30, cached_input_tokens=cached),
                stop_reason="tool_use",
            )
        if self._implementer_calls == 7:
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="dry_imp_7",
                        name="terminal",
                        arguments={"command": f"python3 -B -m unittest discover -s {shlex.quote(self.workdir)} -v"},
                    ),
                ),
                usage=UsageStats(input_tokens=prompt_tokens, output_tokens=40, cached_input_tokens=cached),
                stop_reason="tool_use",
            )
        return CompletionResponse(
            tool_calls=(
                ToolCall(
                    id="dry_imp_8",
                    name="complete_plan",
                    arguments={
                        "summary": f"Patched {app_path} to return a + b and verified via real Hermes tools.",
                        "changes_made": [app_path],
                        "verification_summary": "python3 -m unittest discover exited 0 (Ran 1 test, OK).",
                    },
                ),
            ),
            usage=UsageStats(input_tokens=prompt_tokens, output_tokens=55, cached_input_tokens=cached),
            stop_reason="tool_use",
        )


@dataclass
class HermesOrchestratorSetup:
    """Complete assembled wiring for running ``Orchestrator`` on top of a Hermes checkout."""

    checkout: HermesCheckout
    tool_runtime: HermesToolRuntime
    orchestrator: Orchestrator
    planner_status: RoleRuntimeStatus
    implementer_status: RoleRuntimeStatus
    terminal_backend: str
    dry_run: bool = False
    workdir: str | None = None

    def close(self) -> None:
        self.tool_runtime.close()


def check_hermes_status(
    checkout: HermesCheckout,
    *,
    planner_provider: str | None = None,
    planner_model: str | None = None,
    planner_effort: str | None = None,
    implementer_provider: str | None = None,
    implementer_model: str | None = None,
    implementer_effort: str | None = None,
    toolsets: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Inspect Hermes wiring, tool availability, and provider login readiness (no LLM call)."""
    cfg_bundle = load_orchestrator_config_from_hermes(checkout)
    p_spec: ModelSpec = cfg_bundle["planner_spec"]
    i_spec: ModelSpec = cfg_bundle["implementer_spec"]

    if planner_provider or planner_model or planner_effort:
        p_spec = ModelSpec(
            provider=planner_provider or p_spec.provider,
            model=planner_model or p_spec.model,
            reasoning_effort=parse_reasoning_effort(planner_effort, p_spec.reasoning_effort),
            max_output_tokens=p_spec.max_output_tokens,
        )
    if implementer_provider or implementer_model or implementer_effort:
        i_spec = ModelSpec(
            provider=implementer_provider or i_spec.provider,
            model=implementer_model or i_spec.model,
            reasoning_effort=parse_reasoning_effort(implementer_effort, i_spec.reasoning_effort),
            max_output_tokens=i_spec.max_output_tokens,
        )

    resolved_toolsets = list(toolsets) if toolsets is not None else cfg_bundle["toolsets"]
    tool_runtime = HermesToolRuntime(checkout, enabled_toolsets=resolved_toolsets)
    planner_status = resolve_hermes_role_runtime(checkout, role="planner", spec=p_spec)
    implementer_status = resolve_hermes_role_runtime(checkout, role="implementer", spec=i_spec)

    return {
        "hermes_root": str(checkout.hermes_root),
        "hermes_home": str(checkout.hermes_home),
        "terminal_backend": cfg_bundle["terminal_backend"],
        "toolsets": resolved_toolsets,
        "tools": tool_runtime.tool_names,
        "planner": planner_status,
        "implementer": implementer_status,
        "orchestrator_config": cfg_bundle["orchestrator_config"],
    }


def create_dry_run_workspace(runtime: HermesToolRuntime) -> str:
    """Atomically reserve a new directory in the tool backend; never delete it."""
    result = runtime.execute("terminal", {"command": 'mktemp -d "${TMPDIR:-/tmp}/hermes-orchestrator-XXXXXXXX"'})
    if result.is_error:
        raise RuntimeError(f"Could not create dry-run workspace: {result.output}")
    try:
        payload = json.loads(result.output)
        workdir = payload["output"].strip()
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RuntimeError("Could not parse dry-run workspace from terminal output") from exc
    if not workdir.startswith("/") or "\n" in workdir or not workdir.rsplit("/", 1)[-1].startswith("hermes-orchestrator-"):
        raise RuntimeError("Unexpected dry-run workspace path")
    return workdir


def dry_run_tools_verified(results: list[ToolExecutionResult]) -> bool:
    expected = [("write_file", False), ("write_file", False), ("terminal", True),
                ("patch", False), ("read_file", False), ("terminal", False)]
    if [(r.name, r.is_error) for r in results] != expected:
        return False
    return "AssertionError" in results[2].output and "Ran 1 test" in results[-1].output and "OK" in results[-1].output


def build_dry_run_setup(
    checkout: HermesCheckout,
    *,
    toolsets: Iterable[str] | None = None,
    on_event: Callable[[OrchestratorEvent], None] | None = None,
) -> HermesOrchestratorSetup:
    """Assemble ``Orchestrator`` with REAL Hermes tools + Docker sandbox and scripted models."""
    cfg_bundle = load_orchestrator_config_from_hermes(checkout)
    resolved_toolsets = list(toolsets) if toolsets is not None else cfg_bundle["toolsets"]
    tool_runtime = HermesToolRuntime(checkout, enabled_toolsets=resolved_toolsets)

    missing = {"terminal", "read_file", "write_file", "patch"} - set(tool_runtime.tool_names)
    if missing:
        tool_runtime.close()
        raise RuntimeError(f"Dry run requires enabled tools: {', '.join(sorted(missing))}")
    workdir = create_dry_run_workspace(tool_runtime)
    print(f"Dry-run workspace (retained): {workdir}", flush=True)
    tool_runtime.record_results = True
    planner_spec = ModelSpec(provider="dryrun-planner", model="simulated-planner", reasoning_effort=ReasoningEffort.HIGH)
    implementer_spec = ModelSpec(
        provider="dryrun-implementer", model="simulated-implementer", reasoning_effort=ReasoningEffort.LOW
    )
    driver = DryRunScriptedAdapter(workdir=workdir)
    router = HermesProviderRouter(
        by_provider={
            planner_spec.provider: driver,
            implementer_spec.provider: driver,
        }
    )
    orch = Orchestrator(
        planner_spec=planner_spec,
        implementer_spec=implementer_spec,
        router=router,
        tools=tool_runtime.tools,
        tool_executor=tool_runtime.execute,
        config=cfg_bundle["orchestrator_config"],
        on_event=on_event,
    )
    return HermesOrchestratorSetup(
        checkout=checkout,
        tool_runtime=tool_runtime,
        orchestrator=orch,
        planner_status=RoleRuntimeStatus(role="planner", spec=planner_spec, api_mode="scripted", ready=True),
        implementer_status=RoleRuntimeStatus(role="implementer", spec=implementer_spec, api_mode="scripted", ready=True),
        terminal_backend=cfg_bundle["terminal_backend"],
        dry_run=True,
        workdir=workdir,
    )


def build_hermes_orchestrator(
    checkout: HermesCheckout,
    *,
    planner_provider: str | None = None,
    planner_model: str | None = None,
    planner_effort: str | None = None,
    implementer_provider: str | None = None,
    implementer_model: str | None = None,
    implementer_effort: str | None = None,
    review_policy: str | ReviewPolicy | None = None,
    toolsets: Iterable[str] | None = None,
    require_ready: bool = True,
    on_event: Callable[[OrchestratorEvent], None] | None = None,
) -> HermesOrchestratorSetup:
    """Assemble a live ``Orchestrator`` backed by Hermes's tools and logged-in providers."""
    status = check_hermes_status(
        checkout,
        planner_provider=planner_provider,
        planner_model=planner_model,
        planner_effort=planner_effort,
        implementer_provider=implementer_provider,
        implementer_model=implementer_model,
        implementer_effort=implementer_effort,
        toolsets=toolsets,
    )
    planner_status: RoleRuntimeStatus = status["planner"]
    implementer_status: RoleRuntimeStatus = status["implementer"]

    if require_ready and (not planner_status.ready or not implementer_status.ready):
        problems = []
        if not planner_status.ready:
            problems.append(f"planner ({planner_status.spec.provider}/{planner_status.spec.model}): {planner_status.error}")
        if not implementer_status.ready:
            problems.append(
                f"implementer ({implementer_status.spec.provider}/{implementer_status.spec.model}): {implementer_status.error}"
            )
        raise RuntimeError("Hermes providers are not ready for live execution: " + "; ".join(problems))

    orch_cfg: OrchestratorConfig = status["orchestrator_config"]
    if review_policy is not None:
        orch_cfg = OrchestratorConfig(
            review_policy=parse_review_policy(review_policy, orch_cfg.review_policy),
            max_planner_steps=orch_cfg.max_planner_steps,
            max_implementer_steps=orch_cfg.max_implementer_steps,
            max_review_rounds=orch_cfg.max_review_rounds,
            max_tool_output_chars=orch_cfg.max_tool_output_chars,
            max_episode_tokens=orch_cfg.max_episode_tokens,
            max_retries=orch_cfg.max_retries,
            retry_base_delay_s=orch_cfg.retry_base_delay_s,
            retry_max_delay_s=orch_cfg.retry_max_delay_s,
            planner_system_prompt=orch_cfg.planner_system_prompt,
            implementer_system_prompt=orch_cfg.implementer_system_prompt,
        )

    require_command_approval()
    tool_runtime = HermesToolRuntime(checkout, enabled_toolsets=status["toolsets"])
    p_adapter = _HermesResolvedEndpointAdapter(planner_status)
    i_adapter = _HermesResolvedEndpointAdapter(implementer_status)
    router = HermesProviderRouter(
        by_pair={
            (planner_status.spec.provider, planner_status.spec.model): p_adapter,
            (implementer_status.spec.provider, implementer_status.spec.model): i_adapter,
        },
        by_provider={
            planner_status.spec.provider: p_adapter,
            implementer_status.spec.provider: i_adapter,
        },
    )
    orch = Orchestrator(
        planner_spec=planner_status.spec,
        implementer_spec=implementer_status.spec,
        router=router,
        tools=tool_runtime.tools,
        tool_executor=tool_runtime.execute,
        config=orch_cfg,
        on_event=on_event,
    )
    return HermesOrchestratorSetup(
        checkout=checkout,
        tool_runtime=tool_runtime,
        orchestrator=orch,
        planner_status=planner_status,
        implementer_status=implementer_status,
        terminal_backend=status["terminal_backend"],
        dry_run=False,
    )
