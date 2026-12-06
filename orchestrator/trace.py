from __future__ import annotations

from orchestrator.types import (
    EventKind,
    OrchestratorEvent,
    TurnResult,
    UsageLedger,
)


def format_event(event: OrchestratorEvent) -> str:
    """Format a single OrchestratorEvent into a concise human-readable line."""
    d = event.detail
    kind = event.kind
    phase = event.phase.value.upper()

    if kind == EventKind.PHASE_START:
        return f"[{phase}] start model={d.get('model')}"
    if kind == EventKind.MODEL_CALL:
        in_tok = d.get("input_tokens", 0)
        cached = d.get("cached_input_tokens", 0)
        out_tok = d.get("output_tokens", 0)
        reason_tok = d.get("reasoning_tokens", 0)
        pct = (cached / in_tok * 100.0) if in_tok else 0.0
        return (
            f"[{phase}] {d.get('role')} -> {d.get('provider')}/{d.get('model')} "
            f"(effort={d.get('reasoning_effort')}) | msgs={d.get('lane_messages')} "
            f"bp={d.get('cache_breakpoints')} | in={in_tok} (cached={cached}, {pct:.0f}%) "
            f"out={out_tok} reasoning={reason_tok}"
        )
    if kind == EventKind.TOOL_CALL:
        tag = "RO" if d.get("read_only") else "RW"
        err = " ERROR" if d.get("is_error") else ""
        return (
            f"[{phase}] tool[{tag}] {d.get('tool')}{err} "
            f"({d.get('raw_chars', 0)} chars, omitted={d.get('omitted_chars', 0)})"
        )
    if kind == EventKind.TOOL_BLOCKED:
        return f"[{phase}] BLOCKED tool={d.get('tool')} reason={d.get('reason')}"
    if kind == EventKind.HANDOFF_TO_IMPLEMENTER:
        return (
            f"[HANDOFF -> IMPLEMENTER] goal={d.get('goal')!r} "
            f"steps={d.get('steps')} resume={d.get('effective_resume_mode')} "
            f"(requested={d.get('requested_resume_mode')}, episode_msgs={d.get('episode_messages')})"
        )
    if kind == EventKind.HANDOFF_TO_PLANNER:
        return (
            f"[HANDOFF -> PLANNER] status={d.get('status')} "
            f"trigger={d.get('trigger_hit') or 'none'} "
            f"capsule={d.get('report_chars', 0)} chars "
            f"(omitted_raw_tool_chars={d.get('raw_chars_omitted', 0)})"
        )
    if kind == EventKind.PROTOCOL_RECOVERY:
        return f"[{phase}] PROTOCOL_RECOVERY reason={d.get('reason')} tool={d.get('tool', '-')}"
    if kind == EventKind.PROVIDER_ERROR:
        retry_note = ""
        if d.get("will_retry"):
            retry_note = (
                f" retrying_in={d.get('retry_delay_s')}s "
                f"(attempt {d.get('attempt')}/{d.get('max_attempts')})"
            )
        return (
            f"[{phase}] PROVIDER_ERROR provider={d.get('provider')} "
            f"status={d.get('status_code')} retryable={d.get('retryable')}{retry_note} msg={d.get('message')}"
        )
    if kind == EventKind.TURN_COMPLETE:
        fast = " (fast_path)" if d.get("fast_path") else ""
        return f"[COMPLETE] status={d.get('status')}{fast}"
    return f"[{phase}] {kind.value}: {d}"


def format_usage_ledger(ledger: UsageLedger) -> str:
    """Format a UsageLedger showing per-role, per-model, and handoff/cache summary."""
    lines = ["=== Orchestrator Usage & Cache Summary ==="]
    total = ledger.total()
    lines.append(
        f"Total: calls={total.calls}, in={total.input_tokens} "
        f"(cached={total.cached_input_tokens}, {total.cache_hit_ratio * 100:.1f}%), "
        f"out={total.output_tokens}, reasoning={total.reasoning_tokens}"
    )
    lines.append(
        f"Handoffs: to_implementer={ledger.handoffs_to_implementer}, "
        f"to_planner={ledger.handoffs_to_planner}, "
        f"raw_tool_chars_omitted_from_planner={ledger.implementer_raw_chars_omitted}"
    )
    lines.append("By Role:")
    for role, bucket in ledger.by_role.items():
        lines.append(
            f"  - {role}: calls={bucket.calls}, in={bucket.input_tokens} "
            f"(cached={bucket.cached_input_tokens}, {bucket.cache_hit_ratio * 100:.1f}%), "
            f"out={bucket.output_tokens}, reasoning={bucket.reasoning_tokens}"
        )
    lines.append("By Model:")
    for model_label, bucket in ledger.by_model.items():
        lines.append(
            f"  - {model_label}: calls={bucket.calls}, in={bucket.input_tokens} "
            f"(cached={bucket.cached_input_tokens}, {bucket.cache_hit_ratio * 100:.1f}%), "
            f"out={bucket.output_tokens}, reasoning={bucket.reasoning_tokens}"
        )
    return "\n".join(lines)


def format_turn_trace(result: TurnResult) -> str:
    """Format all events and turn usage from a TurnResult."""
    lines = [format_event(ev) for ev in result.events]
    lines.append(format_usage_ledger(result.usage))
    return "\n".join(lines)
