from __future__ import annotations

import unittest
from typing import Any

from orchestrator import (
    CallableAdapter,
    CompletionRequest,
    CompletionResponse,
    EventKind,
    ImplementerEpisode,
    ModelSpec,
    OrchestrationStatus,
    Orchestrator,
    OrchestratorConfig,
    Phase,
    PlanPacket,
    ProviderRouter,
    ReasoningEffort,
    ResumeMode,
    ReviewPolicy,
    ToolCall,
    ToolDef,
    ToolExecutionResult,
    UsageStats,
)


def make_specs() -> tuple[ModelSpec, ModelSpec]:
    return (
        ModelSpec("anthropic", "claude-opus-4-6", ReasoningEffort.HIGH),
        ModelSpec("openai", "gpt-5.4-mini", ReasoningEffort.LOW),
    )


def make_tools() -> list[ToolDef]:
    return [
        ToolDef(
            name="read_file",
            description="Read a file",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
            read_only=True,
        ),
        ToolDef(
            name="write_file",
            description="Write a file",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            },
            read_only=False,
        ),
        ToolDef(
            name="run_tests",
            description="Run tests",
            parameters={"type": "object", "properties": {}},
            read_only=True,
        ),
    ]


class TestOrchestratorFlows(unittest.TestCase):
    def test_direct_planner_response_with_read_only_tool_zero_implementer_calls(self) -> None:
        planner_spec, impl_spec = make_specs()
        planner_calls = 0
        impl_calls = 0

        def on_planner(req: CompletionRequest) -> CompletionResponse:
            nonlocal planner_calls
            planner_calls += 1
            if planner_calls == 1:
                return CompletionResponse(
                    tool_calls=(ToolCall(id="p1", name="read_file", arguments={"path": "a.py"}),),
                    usage=UsageStats(input_tokens=100, output_tokens=20),
                )
            return CompletionResponse(
                content="a.py defines foo().",
                usage=UsageStats(input_tokens=140, cached_input_tokens=90, output_tokens=15),
            )

        def on_impl(req: CompletionRequest) -> CompletionResponse:
            nonlocal impl_calls
            impl_calls += 1
            return CompletionResponse(content="should not be called")

        router = ProviderRouter(
            {
                "anthropic": CallableAdapter(on_planner),
                "openai": CallableAdapter(on_impl),
            }
        )
        orch = Orchestrator(
            planner_spec=planner_spec,
            implementer_spec=impl_spec,
            router=router,
            tools=make_tools(),
            tool_executor=lambda name, args: "def foo(): pass",
        )

        res = orch.run_turn("What does a.py define?")
        self.assertEqual(res.status, OrchestrationStatus.SUCCEEDED)
        self.assertEqual(res.response, "a.py defines foo().")
        self.assertEqual(impl_calls, 0)
        self.assertEqual(res.usage.handoffs_to_implementer, 0)
        self.assertEqual(res.usage.by_role["planner"].calls, 2)

    def test_smart_fast_path_vs_always_review_policy(self) -> None:
        planner_spec, impl_spec = make_specs()

        def make_router(review_policy: ReviewPolicy) -> tuple[Orchestrator, list[str]]:
            phases_seen: list[str] = []

            def on_planner(req: CompletionRequest) -> CompletionResponse:
                phases_seen.append(f"planner:{len(req.messages)}")
                if req.messages[-1].role == "user":
                    return CompletionResponse(
                        tool_calls=(
                            ToolCall(
                                id="p1",
                                name="submit_plan",
                                arguments={
                                    "goal": "Update config",
                                    "context_summary": "Simple edit",
                                    "steps": ["Edit cfg.py", "Run tests"],
                                    "verification": ["run_tests passes"],
                                },
                            ),
                        ),
                        usage=UsageStats(input_tokens=100, output_tokens=40),
                    )
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="p2",
                            name="accept_implementation",
                            arguments={"final_response": "Reviewed and accepted."},
                        ),
                    ),
                    usage=UsageStats(input_tokens=150, cached_input_tokens=100, output_tokens=20),
                )

            def on_impl(req: CompletionRequest) -> CompletionResponse:
                phases_seen.append(f"impl:{len(req.messages)}")
                if len(req.messages) == 1:
                    return CompletionResponse(
                        tool_calls=(
                            ToolCall(id="i1", name="write_file", arguments={"path": "cfg.py", "content": "X=1"}),
                            ToolCall(id="i2", name="run_tests", arguments={}),
                        ),
                        usage=UsageStats(input_tokens=80, output_tokens=30),
                    )
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="i3",
                            name="complete_plan",
                            arguments={
                                "summary": "Updated cfg.py and tests passed.",
                                "changes_made": ["cfg.py"],
                                "verification_summary": "run_tests passed",
                            },
                        ),
                    ),
                    usage=UsageStats(input_tokens=120, cached_input_tokens=70, output_tokens=25),
                )

            router = ProviderRouter(
                {"anthropic": CallableAdapter(on_planner), "openai": CallableAdapter(on_impl)}
            )
            orch = Orchestrator(
                planner_spec=planner_spec,
                implementer_spec=impl_spec,
                router=router,
                tools=make_tools(),
                tool_executor=lambda name, args: "ok",
                config=OrchestratorConfig(review_policy=review_policy),
            )
            return orch, phases_seen

        # SMART skips review when clean + verified
        orch_smart, seen_smart = make_router(ReviewPolicy.SMART)
        res_smart = orch_smart.run_turn("Update cfg")
        self.assertEqual(res_smart.status, OrchestrationStatus.SUCCEEDED)
        self.assertEqual(res_smart.response, "Updated cfg.py and tests passed.")
        self.assertEqual([s for s in seen_smart if s.startswith("planner:")], ["planner:1"])

        # ALWAYS wakes planner for review
        orch_always, seen_always = make_router(ReviewPolicy.ALWAYS)
        res_always = orch_always.run_turn("Update cfg")
        self.assertEqual(res_always.status, OrchestrationStatus.SUCCEEDED)
        self.assertEqual(res_always.response, "Reviewed and accepted.")
        self.assertEqual(len([s for s in seen_always if s.startswith("planner:")]), 2)

    def test_escalation_continue_vs_fresh_episode_modes(self) -> None:
        planner_spec, impl_spec = make_specs()

        def run_with_resume_mode(mode: str) -> tuple[list[int], list[str]]:
            impl_msg_counts: list[int] = []
            handoff_modes: list[str] = []

            def on_planner(req: CompletionRequest) -> CompletionResponse:
                if req.messages[-1].role == "user":
                    return CompletionResponse(
                        tool_calls=(
                            ToolCall(
                                id="p1",
                                name="submit_plan",
                                arguments={
                                    "goal": "Step 1",
                                    "context_summary": "ctx",
                                    "steps": ["Write file"],
                                    "replan_triggers": ["Hit edge case"],
                                },
                            ),
                        )
                    )
                if "status: needs_review" in req.messages[-1].content:
                    return CompletionResponse(
                        tool_calls=(
                            ToolCall(
                                id="p2",
                                name="submit_plan",
                                arguments={
                                    "goal": "Step 2",
                                    "context_summary": "Handle edge case",
                                    "steps": ["Finish file"],
                                    "resume_mode": mode,
                                    "require_review": True,
                                },
                            ),
                        )
                    )
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="p3",
                            name="accept_implementation",
                            arguments={"final_response": "All done."},
                        ),
                    )
                )

            impl_turn = 0

            def on_impl(req: CompletionRequest) -> CompletionResponse:
                nonlocal impl_turn
                impl_turn += 1
                impl_msg_counts.append(len(req.messages))
                if impl_turn == 1:
                    return CompletionResponse(
                        tool_calls=(
                            ToolCall(
                                id="i1",
                                name="request_planner_review",
                                arguments={
                                    "status": "needs_review",
                                    "summary": "Need guidance on edge case",
                                    "trigger_hit": "Hit edge case",
                                },
                            ),
                        )
                    )
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="i2",
                            name="complete_plan",
                            arguments={"summary": "Handled edge case."},
                        ),
                    )
                )

            router = ProviderRouter(
                {"anthropic": CallableAdapter(on_planner), "openai": CallableAdapter(on_impl)}
            )
            orch = Orchestrator(
                planner_spec=planner_spec,
                implementer_spec=impl_spec,
                router=router,
                tools=make_tools(),
                tool_executor=lambda name, args: "ok",
            )
            res = orch.run_turn("Do task")
            for ev in res.events:
                if ev.kind == EventKind.HANDOFF_TO_IMPLEMENTER:
                    handoff_modes.append(ev.detail["effective_resume_mode"])
            return impl_msg_counts, handoff_modes

        counts_cont, modes_cont = run_with_resume_mode("continue")
        # Round 1: [user(plan1)], Round 2: [user(plan1), assistant(req_review), tool(escalated), user(plan2)] => 4 msgs
        self.assertEqual(counts_cont, [1, 4])
        self.assertEqual(modes_cont, ["fresh", "continue"])

        counts_fresh, modes_fresh = run_with_resume_mode("fresh")
        # Fresh resets episode back to 1 message
        self.assertEqual(counts_fresh, [1, 1])
        self.assertEqual(modes_fresh, ["fresh", "fresh"])

    def test_continue_falls_back_to_fresh_when_episode_exceeds_token_cap_or_model_changes(self) -> None:
        planner_spec, impl_spec = make_specs()

        # Verify ImplementerEpisode.can_continue guards directly
        plan = PlanPacket(goal="g", context_summary="c" * 200, steps=("s1",))
        ep = ImplementerEpisode.start_fresh("sys", impl_spec, plan)
        self.assertTrue(ep.can_continue(impl_spec, max_episode_tokens=1000))
        self.assertFalse(ep.can_continue(impl_spec, max_episode_tokens=10))
        different_model = ModelSpec("anthropic", "claude-sonnet-4-6", ReasoningEffort.LOW)
        self.assertFalse(ep.can_continue(different_model, max_episode_tokens=1000))

        # Verify engine falls back to FRESH when max_episode_tokens is tiny
        handoff_modes: list[str] = []

        def on_planner(req: CompletionRequest) -> CompletionResponse:
            if req.messages[-1].role == "user":
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="p1",
                            name="submit_plan",
                            arguments={"goal": "G1", "context_summary": "x" * 100, "steps": ["Do"]},
                        ),
                    )
                )
            if "status: needs_review" in req.messages[-1].content:
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="p2",
                            name="submit_plan",
                            arguments={
                                "goal": "G2",
                                "context_summary": "y",
                                "steps": ["Finish"],
                                "resume_mode": "continue",
                            },
                        ),
                    )
                )
            return CompletionResponse(
                tool_calls=(ToolCall(id="p3", name="accept_implementation", arguments={"final_response": "Done"}),)
            )

        turn = 0

        def on_impl(req: CompletionRequest) -> CompletionResponse:
            nonlocal turn
            turn += 1
            if turn == 1:
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="i1",
                            name="request_planner_review",
                            arguments={"status": "needs_review", "summary": "Escalating"},
                        ),
                    )
                )
            return CompletionResponse(
                tool_calls=(ToolCall(id="i2", name="complete_plan", arguments={"summary": "Done"}),)
            )

        orch = Orchestrator(
            planner_spec=planner_spec,
            implementer_spec=impl_spec,
            router=ProviderRouter({"anthropic": CallableAdapter(on_planner), "openai": CallableAdapter(on_impl)}),
            tools=make_tools(),
            tool_executor=lambda n, a: "ok",
            config=OrchestratorConfig(max_episode_tokens=20),
        )
        res = orch.run_turn("Run")
        for ev in res.events:
            if ev.kind == EventKind.HANDOFF_TO_IMPLEMENTER:
                handoff_modes.append(ev.detail["effective_resume_mode"])
        self.assertEqual(handoff_modes, ["fresh", "fresh"])

    def test_smart_review_catches_hallucinated_completion_when_tool_failed(self) -> None:
        planner_spec, impl_spec = make_specs()
        planner_round = 0

        def on_planner(req: CompletionRequest) -> CompletionResponse:
            nonlocal planner_round
            planner_round += 1
            if planner_round == 1:
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="p1",
                            name="submit_plan",
                            arguments={"goal": "Fix bug", "context_summary": "ctx", "steps": ["Edit & test"]},
                        ),
                    )
                )
            if planner_round == 2:
                # Telemetry must reveal failed_tool_calls: run_tests even though implementer claimed completed!
                last_content = req.messages[-1].content
                self.assertIn("failed_tool_calls: run_tests", last_content)
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="p2",
                            name="submit_plan",
                            arguments={
                                "goal": "Fix failing test",
                                "context_summary": "run_tests failed in previous run",
                                "steps": ["Fix code and rerun run_tests"],
                                "require_review": True,
                                "resume_mode": "continue",
                            },
                        ),
                    )
                )
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="p3",
                        name="accept_implementation",
                        arguments={"final_response": "Fixed and verified."},
                    ),
                )
            )

        impl_step = 0

        def on_impl(req: CompletionRequest) -> CompletionResponse:
            nonlocal impl_step
            impl_step += 1
            if impl_step == 1:
                return CompletionResponse(
                    tool_calls=(ToolCall(id="i1", name="run_tests", arguments={}),)
                )
            if impl_step == 2:
                # Weak model falsely claims complete_plan despite failed run_tests!
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="i2",
                            name="complete_plan",
                            arguments={"summary": "All good!", "verification_summary": "claimed passed"},
                        ),
                    )
                )
            if impl_step == 3:
                return CompletionResponse(
                    tool_calls=(ToolCall(id="i3", name="run_tests", arguments={}),)
                )
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="i4",
                        name="complete_plan",
                        arguments={"summary": "Actually fixed now.", "verification_summary": "1/1 passed"},
                    ),
                )
            )

        test_calls = 0

        def exec_tool(name: str, args: dict[str, Any]) -> ToolExecutionResult:
            nonlocal test_calls
            if name == "run_tests":
                test_calls += 1
                if test_calls == 1:
                    return ToolExecutionResult("", name, "AssertionError: 1 != 2", is_error=True)
                return ToolExecutionResult("", name, "1/1 passed", is_error=False)
            return ToolExecutionResult("", name, "ok")

        orch = Orchestrator(
            planner_spec=planner_spec,
            implementer_spec=impl_spec,
            router=ProviderRouter({"anthropic": CallableAdapter(on_planner), "openai": CallableAdapter(on_impl)}),
            tools=make_tools(),
            tool_executor=exec_tool,
            config=OrchestratorConfig(review_policy=ReviewPolicy.SMART),
        )
        res = orch.run_turn("Fix the bug")
        self.assertEqual(res.status, OrchestrationStatus.SUCCEEDED)
        self.assertEqual(res.response, "Fixed and verified.")
        self.assertEqual(len(res.reports), 2)

    def test_request_user_input_pauses_turn(self) -> None:
        planner_spec, impl_spec = make_specs()

        def on_planner(req: CompletionRequest) -> CompletionResponse:
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="p1",
                        name="request_user_input",
                        arguments={"question": "Should we drop legacy support?", "reason": "Breaking change"},
                    ),
                )
            )

        orch = Orchestrator(
            planner_spec=planner_spec,
            implementer_spec=impl_spec,
            router=ProviderRouter({"anthropic": CallableAdapter(on_planner), "openai": CallableAdapter(on_planner)}),
            tools=make_tools(),
            tool_executor=lambda n, a: "ok",
        )
        res = orch.run_turn("Clean up legacy code")
        self.assertEqual(res.status, OrchestrationStatus.NEEDS_USER_INPUT)
        self.assertEqual(res.response, "Should we drop legacy support?")


if __name__ == "__main__":
    unittest.main()
