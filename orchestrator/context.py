from __future__ import annotations

import json

from orchestrator.types import (
    ImplementerReport,
    Message,
    ModelSpec,
    PlanPacket,
)


def truncate_output(text: str, max_chars: int) -> tuple[str, int]:
    """Truncate oversized tool output while keeping head (60%) and tail (40%)."""
    if max_chars <= 0:
        return "", len(text)
    if len(text) <= max_chars:
        return text, 0
    head_len = max(1, int(max_chars * 0.6))
    tail_len = max(0, max_chars - head_len)
    omitted = len(text) - head_len - tail_len
    marker = f"\n...[truncated {omitted} chars]...\n"
    if tail_len == 0:
        return text[:head_len] + marker, omitted
    return text[:head_len] + marker + text[-tail_len:], omitted


def render_plan_packet(plan: PlanPacket, is_continuation: bool = False) -> str:
    """Render a structured PlanPacket for the implementer lane."""
    header = "[PLAN_CONTINUATION]" if is_continuation else "[PLAN_HANDOFF]"
    lines = [
        header,
        f"goal: {plan.goal}",
        f"context_summary: {plan.context_summary}",
        "steps:",
    ]
    for idx, step in enumerate(plan.steps, start=1):
        lines.append(f"  {idx}. {step}")

    if plan.verification:
        lines.append("verification:")
        for check in plan.verification:
            lines.append(f"  - {check}")

    if plan.replan_triggers:
        lines.append("replan_triggers (STOP and call `request_planner_review` if any of these hold):")
        for trigger in plan.replan_triggers:
            lines.append(f"  - {trigger}")

    lines.append(
        "instructions: Execute the steps above. When finished and verified, call `complete_plan`. "
        "If blocked or a replan trigger holds, call `request_planner_review` immediately."
    )
    return "\n".join(lines)


def render_implementer_report(
    report: ImplementerReport,
    review_budget_remaining: int | None = None,
) -> str:
    """Render a compact ImplementerReport capsule + ground-truth telemetry for the planner."""
    lines = [
        "[IMPLEMENTER_REPORT]",
        f"status: {report.status.value}",
        f"trigger_hit: {report.trigger_hit or 'none'}",
        f"protocol_recovered: {str(report.protocol_recovered).lower()}",
        f"summary: {report.summary}",
    ]

    if report.changes_made:
        lines.append("changes_made:")
        for item in report.changes_made:
            lines.append(f"  - {item}")
    else:
        lines.append("changes_made: none")

    lines.append(f"verification_summary: {report.verification_summary or 'none'}")

    if report.open_questions:
        lines.append("open_questions:")
        for question in report.open_questions:
            lines.append(f"  - {question}")

    if report.telemetry is not None:
        t = report.telemetry
        lines.extend(
            [
                "ground_truth_telemetry:",
                f"  steps_taken: {t.steps_taken}",
                f"  tool_calls_count: {t.tool_calls_count}",
                f"  read_only_tool_calls: {', '.join(t.read_only_tool_calls) if t.read_only_tool_calls else 'none'}",
                f"  mutating_tool_calls: {', '.join(t.mutating_tool_calls) if t.mutating_tool_calls else 'none'}",
                f"  failed_tool_calls: {', '.join(t.failed_tool_calls) if t.failed_tool_calls else 'none'}",
            ]
        )

    if review_budget_remaining is not None:
        lines.append(f"review_rounds_remaining: {review_budget_remaining}")
        if review_budget_remaining <= 0:
            lines.append(
                "review_constraint: No review rounds remain. Conclude with `accept_implementation`, "
                "`request_user_input`, or a direct response without calling `submit_plan`."
            )

    return "\n".join(lines)


class PlannerLane:
    """Append-only context lane owned by the planner model across turns and reviews."""

    def __init__(self, system_prompt: str) -> None:
        self.system_prompt = system_prompt
        self._messages: list[Message] = []
        self._turn_anchors: list[int] = []

    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    def append(self, msg: Message) -> None:
        self._messages.append(msg)

    def mark_turn_anchor(self) -> None:
        if self._messages:
            idx = len(self._messages) - 1
            if not self._turn_anchors or self._turn_anchors[-1] != idx:
                self._turn_anchors.append(idx)

    def cache_breakpoints(self) -> tuple[int, ...]:
        if not self._messages:
            return ()
        points: list[int] = []
        if self._turn_anchors:
            last_anchor = self._turn_anchors[-1]
            if 0 <= last_anchor < len(self._messages):
                points.append(last_anchor)
        latest = len(self._messages) - 1
        if latest not in points:
            points.append(latest)
        return tuple(sorted(points))


class ImplementerEpisode:
    """Append-only context lane scoped to executing a PlanPacket (optionally continued)."""

    def __init__(self, system_prompt: str, cache_scope_key: str) -> None:
        self.system_prompt = system_prompt
        self.cache_scope_key = cache_scope_key
        self._messages: list[Message] = []
        self.raw_tool_chars: int = 0

    @classmethod
    def start_fresh(
        cls,
        system_prompt: str,
        spec: ModelSpec,
        plan: PlanPacket,
    ) -> ImplementerEpisode:
        episode = cls(system_prompt=system_prompt, cache_scope_key=spec.cache_scope_key)
        episode.append(
            Message(role="user", content=render_plan_packet(plan, is_continuation=False))
        )
        return episode

    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    def append(self, msg: Message) -> None:
        self._messages.append(msg)

    def can_continue(self, spec: ModelSpec, max_episode_tokens: int) -> bool:
        return (
            self.cache_scope_key == spec.cache_scope_key
            and self.estimated_tokens < max_episode_tokens
        )

    def append_continuation(self, plan: PlanPacket) -> None:
        self._messages.append(
            Message(role="user", content=render_plan_packet(plan, is_continuation=True))
        )

    @property
    def estimated_tokens(self) -> int:
        total_chars = 0
        for msg in self._messages:
            total_chars += len(msg.content)
            for tc in msg.tool_calls:
                total_chars += len(tc.name) + len(json.dumps(tc.arguments))
        return total_chars // 4

    def cache_breakpoints(self) -> tuple[int, ...]:
        if not self._messages:
            return ()
        latest = len(self._messages) - 1
        if latest == 0:
            return (0,)
        return (0, latest)
