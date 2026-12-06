from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from orchestrator import (
    AnthropicMessagesAdapter,
    CallableAdapter,
    CompletionRequest,
    CompletionResponse,
    ModelSpec,
    OpenAICompatibleAdapter,
    Orchestrator,
    OrchestratorConfig,
    ProviderRouter,
    ReasoningEffort,
    ReviewPolicy,
    ToolCall,
    ToolDef,
    ToolExecutionResult,
    UsageStats,
    format_event,
    format_usage_ledger,
)


def make_demo_workspace() -> tuple[dict[str, str], list[ToolDef], Any]:
    files: dict[str, str] = {
        "pricing.py": (
            "def compute_total(unit_price: float, qty: int, discount_rate: float = 0.0) -> float:\n"
            "    if not 0.0 <= discount_rate <= 1.0:\n"
            "        raise ValueError(f'discount_rate must be in [0, 1], got {discount_rate}')\n"
            "    return round(unit_price * qty * (1.0 - discount_rate), 2)\n"
        ),
        "legacy_caller.py": (
            "from pricing import compute_total\n\n"
            "def checkout_vip(unit_price: float, qty: int) -> float:\n"
            "    # Legacy caller passes whole-number percentage 15 for 15%.\n"
            "    return compute_total(unit_price, qty, discount_rate=15)\n"
        ),
    }

    tools = [
        ToolDef(
            name="read_file",
            description="Read a file from the workspace.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            read_only=True,
        ),
        ToolDef(
            name="write_file",
            description="Write updated contents to a workspace file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            read_only=False,
        ),
        ToolDef(
            name="run_checks",
            description="Run pricing and legacy caller verification checks.",
            parameters={"type": "object", "properties": {}},
            read_only=True,
        ),
    ]

    def execute_tool(name: str, args: dict[str, Any]) -> ToolExecutionResult:
        if name == "read_file":
            path = str(args.get("path", ""))
            if path not in files:
                return ToolExecutionResult("", name, f"File not found: {path}", is_error=True)
            return ToolExecutionResult("", name, files[path])

        if name == "write_file":
            path = str(args.get("path", ""))
            content = str(args.get("content", ""))
            files[path] = content
            return ToolExecutionResult("", name, f"Wrote {len(content)} chars to {path}.")

        if name == "run_checks":
            ns: dict[str, Any] = {}
            exec(files["pricing.py"], ns)
            compute_total = ns["compute_total"]
            try:
                # Check tiered behavior + legacy caller
                t1 = compute_total(10.0, 10)  # tier: 10+ => 10%
                t2 = compute_total(10.0, 50)  # tier: 50+ => 20%
                legacy_ns = {"compute_total": compute_total}
                legacy_code = files["legacy_caller.py"].replace("from pricing import compute_total\n", "")
                exec(legacy_code, legacy_ns)
                vip = legacy_ns["checkout_vip"](10.0, 2)
                if round(t1, 2) != 90.0 or round(t2, 2) != 400.0 or round(vip, 2) != 17.0:
                    raise AssertionError(f"Unexpected totals: t1={t1}, t2={t2}, vip={vip}")
                return ToolExecutionResult("", name, "3/3 checks passed (tier10, tier50, checkout_vip).")
            except Exception as exc:
                # Emit verbose multi-line log to demonstrate that raw implementer logs stay out of PlannerLane.
                verbose_frames = "\n".join(
                    f"  frame[{i}]: pricing.compute_total(unit_price=10.0, qty=2, discount_rate=15) -> validating bounds"
                    for i in range(1, 25)
                )
                return ToolExecutionResult(
                    "",
                    name,
                    f"FAILED: {type(exc).__name__}: {exc}\nTraceback (most recent call last):\n{verbose_frames}\n"
                    "Hint: legacy_caller.py passed discount_rate=15 (whole-number percent > 1.0).",
                    is_error=True,
                )

        return ToolExecutionResult("", name, f"Unknown tool: {name}", is_error=True)

    return files, tools, execute_tool


class SimulatedCachingRouter:
    """Simulates isolated per-provider prompt caching and scripted Planner/Implementer calls."""

    def __init__(self) -> None:
        self._last_prefixes: dict[str, list[str]] = {}

    def _serialize_msg(self, msg: Any) -> str:
        return json.dumps(
            {
                "role": msg.role,
                "content": msg.content,
                "tool_calls": [(tc.id, tc.name, tc.arguments) for tc in msg.tool_calls],
                "tool_call_id": msg.tool_call_id,
            },
            sort_keys=True,
        )

    def _measure_usage(
        self,
        request: CompletionRequest,
        output_tokens: int,
        reasoning_tokens: int,
        latency_ms: float,
    ) -> UsageStats:
        # Caches are strictly scoped to provider:model (never shared across providers).
        scope = request.spec.cache_scope_key
        serialized = [request.system_prompt] + [self._serialize_msg(m) for m in request.messages]
        prior = self._last_prefixes.get(scope, [])

        prefix_len = 0
        for a, b in zip(prior, serialized):
            if a == b:
                prefix_len += 1
            else:
                break

        total_chars = sum(len(x) for x in serialized)
        cached_chars = sum(len(x) for x in serialized[:prefix_len])
        self._last_prefixes[scope] = serialized

        input_tokens = max(50, total_chars // 3)
        cached_tokens = min(input_tokens, cached_chars // 3) if prefix_len > 0 else 0
        return UsageStats(
            input_tokens=input_tokens,
            cached_input_tokens=cached_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            latency_ms=latency_ms,
        )

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        if request.spec.provider == "anthropic":
            return self._planner_complete(request)
        return self._implementer_complete(request)

    def _planner_complete(self, request: CompletionRequest) -> CompletionResponse:
        msgs = request.messages
        # Turn 2 follow-up question (last message is user asking why)
        if len(msgs) >= 2 and msgs[-1].role == "user" and "Why normalize" in msgs[-1].content:
            return CompletionResponse(
                content=(
                    "Normalizing in `legacy_caller.py` keeps `compute_total` strict (`0.0 <= discount_rate <= 1.0`), "
                    "preventing silent 100x errors from ambiguous fractional vs. whole-percent inputs."
                ),
                usage=self._measure_usage(request, output_tokens=48, reasoning_tokens=180, latency_ms=420.0),
                provider_state={
                    "provider": "anthropic",
                    "thinking_blocks": [{"type": "thinking", "thinking": "Checking prior review context."}],
                },
            )

        # Turn 1 step 1: inspect pricing.py (read-only)
        if len(msgs) == 1 and msgs[0].role == "user":
            return CompletionResponse(
                tool_calls=(ToolCall(id="pl_1", name="read_file", arguments={"path": "pricing.py"}),),
                usage=self._measure_usage(request, output_tokens=32, reasoning_tokens=220, latency_ms=510.0),
                provider_state={
                    "provider": "anthropic",
                    "thinking_blocks": [{"type": "thinking", "thinking": "Inspect pricing.py first."}],
                },
            )

        # Turn 1 step 2: after reading pricing.py, submit initial PlanPacket
        if msgs[-1].role == "tool" and msgs[-1].tool_name == "read_file" and len(msgs) == 3:
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="pl_2",
                        name="submit_plan",
                        arguments={
                            "goal": "Add tiered volume discounts (10% at qty>=10, 20% at qty>=50) to pricing.py.",
                            "context_summary": (
                                "pricing.py defines compute_total(unit_price, qty, discount_rate=0.0) "
                                "with strict bounds 0.0 <= discount_rate <= 1.0."
                            ),
                            "steps": [
                                "Apply tiered discount when discount_rate == 0.0 (10% for qty>=10, 20% for qty>=50).",
                                "Run `run_checks` to verify tiered totals and caller compatibility.",
                            ],
                            "verification": ["run_checks passes 3/3 checks."],
                            "replan_triggers": [
                                "Re-plan if legacy callers pass whole-number percentages > 1.0."
                            ],
                        },
                    ),
                ),
                usage=self._measure_usage(request, output_tokens=110, reasoning_tokens=340, latency_ms=680.0),
                provider_state={
                    "provider": "anthropic",
                    "thinking_blocks": [{"type": "thinking", "thinking": "Design tiered discount plan."}],
                },
            )

        # Turn 1 review step 1: after Implementer escalated, read legacy_caller.py
        if msgs[-1].role == "tool" and msgs[-1].tool_name == "submit_plan":
            if "trigger_hit: Re-plan if legacy callers" in msgs[-1].content:
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(id="pl_3", name="read_file", arguments={"path": "legacy_caller.py"}),
                    ),
                    usage=self._measure_usage(request, output_tokens=30, reasoning_tokens=260, latency_ms=490.0),
                    provider_state={
                        "provider": "anthropic",
                        "thinking_blocks": [{"type": "thinking", "thinking": "Inspect legacy_caller.py."}],
                    },
                )
            # Final review after implementer completed
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="pl_5",
                        name="accept_implementation",
                        arguments={
                            "final_response": (
                                "Added tiered volume discounts to `pricing.py` (10% for qty>=10, 20% for qty>=50) "
                                "and updated `legacy_caller.py` to pass `0.15`. All 3/3 checks pass."
                            )
                        },
                    ),
                ),
                usage=self._measure_usage(request, output_tokens=55, reasoning_tokens=190, latency_ms=440.0),
                provider_state={
                    "provider": "anthropic",
                    "thinking_blocks": [{"type": "thinking", "thinking": "Telemetry verified, accept."}],
                },
            )

        # Turn 1 review step 2: after reading legacy_caller.py, continue implementer episode
        return CompletionResponse(
            tool_calls=(
                ToolCall(
                    id="pl_4",
                    name="submit_plan",
                    arguments={
                        "goal": "Update legacy_caller.py to pass 0.15 instead of 15 and re-verify.",
                        "context_summary": "Keep compute_total strict in [0, 1]; fix legacy_caller.py.",
                        "steps": [
                            "Update legacy_caller.py to pass discount_rate=0.15.",
                            "Re-run `run_checks` and confirm 3/3 checks pass.",
                        ],
                        "verification": ["run_checks reports 3/3 checks passed."],
                        "require_review": True,
                        "resume_mode": "continue",
                    },
                ),
            ),
            usage=self._measure_usage(request, output_tokens=85, reasoning_tokens=280, latency_ms=590.0),
            provider_state={
                "provider": "anthropic",
                "thinking_blocks": [{"type": "thinking", "thinking": "Continue active implementer episode."}],
            },
        )

    def _implementer_complete(self, request: CompletionRequest) -> CompletionResponse:
        msgs = request.messages
        # Episode step 1: write updated pricing.py
        if len(msgs) == 1:
            updated_pricing = (
                "def compute_total(unit_price: float, qty: int, discount_rate: float = 0.0) -> float:\n"
                "    if not 0.0 <= discount_rate <= 1.0:\n"
                "        raise ValueError(f'discount_rate must be in [0, 1], got {discount_rate}')\n"
                "    effective = discount_rate\n"
                "    if effective == 0.0:\n"
                "        if qty >= 50:\n"
                "            effective = 0.20\n"
                "        elif qty >= 10:\n"
                "            effective = 0.10\n"
                "    return round(unit_price * qty * (1.0 - effective), 2)\n"
            )
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="im_1",
                        name="write_file",
                        arguments={"path": "pricing.py", "content": updated_pricing},
                    ),
                ),
                usage=self._measure_usage(request, output_tokens=95, reasoning_tokens=40, latency_ms=210.0),
            )

        # Episode step 2: run_checks after writing pricing.py
        if msgs[-1].role == "tool" and msgs[-1].tool_name == "write_file" and len(msgs) == 3:
            return CompletionResponse(
                tool_calls=(ToolCall(id="im_2", name="run_checks", arguments={}),),
                usage=self._measure_usage(request, output_tokens=18, reasoning_tokens=20, latency_ms=130.0),
            )

        # Episode step 3: checks failed due to legacy_caller passing 15 -> escalate!
        if msgs[-1].role == "tool" and msgs[-1].tool_name == "run_checks" and msgs[-1].is_error:
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="im_3",
                        name="request_planner_review",
                        arguments={
                            "status": "needs_review",
                            "trigger_hit": "Re-plan if legacy callers pass whole-number percentages > 1.0.",
                            "summary": (
                                "Updated pricing.py with tiered discounts, but run_checks failed because "
                                "legacy_caller.py passes discount_rate=15."
                            ),
                            "changes_made": ["pricing.py"],
                            "verification_summary": "run_checks failed with ValueError on discount_rate=15.",
                        },
                    ),
                ),
                usage=self._measure_usage(request, output_tokens=68, reasoning_tokens=35, latency_ms=190.0),
            )

        # Continued episode: received [PLAN_CONTINUATION] from planner -> fix legacy_caller.py
        if msgs[-1].role == "user" and "[PLAN_CONTINUATION]" in msgs[-1].content:
            updated_legacy = (
                "from pricing import compute_total\n\n"
                "def checkout_vip(unit_price: float, qty: int) -> float:\n"
                "    return compute_total(unit_price, qty, discount_rate=0.15)\n"
            )
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="im_4",
                        name="write_file",
                        arguments={"path": "legacy_caller.py", "content": updated_legacy},
                    ),
                ),
                usage=self._measure_usage(request, output_tokens=62, reasoning_tokens=25, latency_ms=160.0),
            )

        # Continued episode: run_checks after fixing legacy_caller.py
        if msgs[-1].role == "tool" and msgs[-1].tool_name == "write_file":
            return CompletionResponse(
                tool_calls=(ToolCall(id="im_5", name="run_checks", arguments={}),),
                usage=self._measure_usage(request, output_tokens=18, reasoning_tokens=15, latency_ms=120.0),
            )

        # Continued episode: checks passed -> complete_plan
        return CompletionResponse(
            tool_calls=(
                ToolCall(
                    id="im_6",
                    name="complete_plan",
                    arguments={
                        "summary": "Normalized legacy_caller.py to pass 0.15 and verified all checks pass.",
                        "changes_made": ["pricing.py", "legacy_caller.py"],
                        "verification_summary": "run_checks: 3/3 checks passed (tier10, tier50, checkout_vip).",
                    },
                ),
            ),
            usage=self._measure_usage(request, output_tokens=52, reasoning_tokens=20, latency_ms=150.0),
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal cross-provider planner/implementer demo.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live Anthropic + OpenAI APIs via ANTHROPIC_API_KEY and OPENAI_API_KEY.",
    )
    args = parser.parse_args()

    planner_spec = ModelSpec(
        provider="anthropic",
        model=os.environ.get("PLANNER_MODEL", "claude-opus-4-6"),
        reasoning_effort=ReasoningEffort.HIGH,
    )
    implementer_spec = ModelSpec(
        provider="openai",
        model=os.environ.get("IMPLEMENTER_MODEL", "gpt-5.4-mini"),
        reasoning_effort=ReasoningEffort.LOW,
    )

    if args.live:
        anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "")
        openai_key = os.environ.get("OPENAI_API_KEY", "")
        if not anthropic_key or not openai_key:
            print(
                "Error: --live requires ANTHROPIC_API_KEY and OPENAI_API_KEY in environment.",
                file=sys.stderr,
            )
            return 1
        router: Any = ProviderRouter(
            {
                "anthropic": AnthropicMessagesAdapter(api_key=anthropic_key),
                "openai": OpenAICompatibleAdapter(api_key=openai_key, provider_name="openai"),
            }
        )
    else:
        router = SimulatedCachingRouter()

    _, tools, executor = make_demo_workspace()
    orchestrator = Orchestrator(
        planner_spec=planner_spec,
        implementer_spec=implementer_spec,
        router=router,
        tools=tools,
        tool_executor=executor,
        config=OrchestratorConfig(review_policy=ReviewPolicy.SMART),
        on_event=lambda ev: print(format_event(ev)),
    )

    print("=== Turn 1: Tiered Discounts Task ===")
    res1 = orchestrator.run_turn(
        "Add tiered volume discounts (10% at qty>=10, 20% at qty>=50) to pricing.py and keep checks green."
    )
    print(f"\nTurn 1 Response ({res1.status.value}):\n{res1.response}\n")

    print("=== Turn 2: Follow-up Question (Planner Cache Hit, 0 Implementer Calls) ===")
    res2 = orchestrator.run_turn(
        "Why normalize in legacy_caller instead of accepting >1.0 in pricing.py?"
    )
    print(f"\nTurn 2 Response ({res2.status.value}):\n{res2.response}\n")

    print(format_usage_ledger(orchestrator.usage))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
