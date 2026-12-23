from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Literal


class ReasoningEffort(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    MAX = "max"


class Phase(str, Enum):
    PLANNING = "planning"
    IMPLEMENTING = "implementing"
    REVIEWING = "reviewing"


class ResumeMode(str, Enum):
    FRESH = "fresh"
    CONTINUE = "continue"


class ReviewPolicy(str, Enum):
    ON_ESCALATION = "on_escalation"
    SMART = "smart"
    ALWAYS = "always"


class ImplementerStatus(str, Enum):
    COMPLETED = "completed"
    NEEDS_REVIEW = "needs_review"
    BLOCKED = "blocked"
    FAILED = "failed"
    BUDGET_EXHAUSTED = "budget_exhausted"


class OrchestrationStatus(str, Enum):
    SUCCEEDED = "succeeded"
    NEEDS_USER_INPUT = "needs_user_input"
    LIMIT_REACHED = "limit_reached"
    FAILED = "failed"


class EventKind(str, Enum):
    PHASE_START = "phase_start"
    MODEL_CALL = "model_call"
    TOOL_CALL = "tool_call"
    TOOL_BLOCKED = "tool_blocked"
    HANDOFF_TO_IMPLEMENTER = "handoff_to_implementer"
    HANDOFF_TO_PLANNER = "handoff_to_planner"
    PROTOCOL_RECOVERY = "protocol_recovery"
    PROVIDER_ERROR = "provider_error"
    TURN_COMPLETE = "turn_complete"


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str
    reasoning_effort: ReasoningEffort = ReasoningEffort.MEDIUM
    temperature: float | None = None
    # Room for the visible answer. Room for thinking is added to it, by reasoning effort.
    max_output_tokens: int = 4096

    @property
    def label(self) -> str:
        return f"{self.provider}/{self.model} (effort={self.reasoning_effort.value})"

    @property
    def cache_scope_key(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass(frozen=True)
class ToolDef:
    name: str
    description: str
    parameters: dict[str, Any]
    read_only: bool = False


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str | None = None
    parse_error: str | None = None


@dataclass(frozen=True)
class ToolExecutionResult:
    call_id: str
    name: str
    output: str
    is_error: bool = False


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    tool_name: str | None = None
    is_error: bool = False
    provider_state: dict[str, Any] | None = None


@dataclass(frozen=True)
class PlanPacket:
    goal: str
    context_summary: str
    steps: tuple[str, ...]
    verification: tuple[str, ...] = ()
    replan_triggers: tuple[str, ...] = ()
    require_review: bool = False
    resume_mode: ResumeMode = ResumeMode.FRESH


@dataclass(frozen=True)
class ExecutionTelemetry:
    steps_taken: int
    tool_calls_count: int
    mutating_tool_calls: tuple[str, ...] = ()
    read_only_tool_calls: tuple[str, ...] = ()
    failed_tool_calls: tuple[str, ...] = ()


@dataclass(frozen=True)
class ImplementerReport:
    status: ImplementerStatus
    summary: str
    changes_made: tuple[str, ...] = ()
    verification_summary: str = ""
    open_questions: tuple[str, ...] = ()
    trigger_hit: str | None = None
    protocol_recovered: bool = False
    telemetry: ExecutionTelemetry | None = None


@dataclass(frozen=True)
class UsageStats:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    latency_ms: float = 0.0

    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.input_tokens - self.cached_input_tokens)

    @property
    def cache_hit_ratio(self) -> float:
        if self.input_tokens <= 0:
            return 0.0
        return min(1.0, max(0.0, self.cached_input_tokens / self.input_tokens))


@dataclass
class BucketUsage:
    calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    latency_ms: float = 0.0

    def add(self, usage: UsageStats) -> None:
        self.calls += 1
        self.input_tokens += usage.input_tokens
        self.cached_input_tokens += usage.cached_input_tokens
        self.output_tokens += usage.output_tokens
        self.reasoning_tokens += usage.reasoning_tokens
        self.latency_ms += usage.latency_ms

    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.input_tokens - self.cached_input_tokens)

    @property
    def cache_hit_ratio(self) -> float:
        if self.input_tokens <= 0:
            return 0.0
        return min(1.0, max(0.0, self.cached_input_tokens / self.input_tokens))


@dataclass
class UsageLedger:
    by_role: dict[str, BucketUsage] = field(default_factory=dict)
    by_model: dict[str, BucketUsage] = field(default_factory=dict)
    handoffs_to_implementer: int = 0
    handoffs_to_planner: int = 0
    implementer_raw_chars_omitted: int = 0

    def record_call(self, role: str, spec: ModelSpec, usage: UsageStats) -> None:
        role_bucket = self.by_role.setdefault(role, BucketUsage())
        role_bucket.add(usage)
        model_bucket = self.by_model.setdefault(spec.label, BucketUsage())
        model_bucket.add(usage)

    def total(self) -> BucketUsage:
        agg = BucketUsage()
        for bucket in self.by_role.values():
            agg.calls += bucket.calls
            agg.input_tokens += bucket.input_tokens
            agg.cached_input_tokens += bucket.cached_input_tokens
            agg.output_tokens += bucket.output_tokens
            agg.reasoning_tokens += bucket.reasoning_tokens
            agg.latency_ms += bucket.latency_ms
        return agg


@dataclass
class OrchestratorEvent:
    kind: EventKind
    phase: Phase
    detail: dict[str, Any]
    timestamp: float = field(default_factory=time.time)


@dataclass
class OrchestratorConfig:
    review_policy: ReviewPolicy = ReviewPolicy.SMART
    max_planner_steps: int = 8
    max_implementer_steps: int = 15
    max_review_rounds: int = 3
    max_tool_output_chars: int = 12000
    max_episode_tokens: int = 24000
    max_retries: int = 3
    retry_base_delay_s: float = 1.0
    retry_max_delay_s: float = 20.0
    planner_system_prompt: str | None = None
    implementer_system_prompt: str | None = None


@dataclass
class TurnResult:
    status: OrchestrationStatus
    response: str
    events: list[OrchestratorEvent]
    usage: UsageLedger
    plans: list[PlanPacket]
    reports: list[ImplementerReport]
