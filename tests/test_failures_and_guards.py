from __future__ import annotations

import unittest
from typing import Any

from orchestrator.providers import _parse_retry_after
from orchestrator import (
    CallableAdapter,
    CompletionRequest,
    CompletionResponse,
    EventKind,
    ImplementerStatus,
    ModelSpec,
    OrchestrationStatus,
    Orchestrator,
    OrchestratorConfig,
    ProviderError,
    ProviderRouter,
    ReasoningEffort,
    ReviewPolicy,
    ToolCall,
    ToolDef,
)


def make_specs() -> tuple[ModelSpec, ModelSpec]:
    return (
        ModelSpec("anthropic", "claude-opus-4-6", ReasoningEffort.HIGH),
        ModelSpec("openai", "gpt-5.4-mini", ReasoningEffort.LOW),
    )


def make_tools() -> list[ToolDef]:
    return [
        ToolDef(name="read_file", description="Read", parameters={}, read_only=True),
        ToolDef(name="write_file", description="Write", parameters={}, read_only=False),
    ]


class TestFailuresAndGuards(unittest.TestCase):
    def test_planner_blocked_from_mutating_tools_in_planning_and_reviewing(self) -> None:
        planner_spec, impl_spec = make_specs()
        executed_mutating = 0
        planner_step = 0

        def on_planner(req: CompletionRequest) -> CompletionResponse:
            nonlocal planner_step
            planner_step += 1
            if planner_step == 1:
                # Attempt mutating tool during PLANNING
                return CompletionResponse(
                    tool_calls=(ToolCall(id="p1", name="write_file", arguments={"path": "x.py"}),)
                )
            if planner_step == 2:
                self.assertIn("blocked during planning", req.messages[-1].content)
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="p2",
                            name="submit_plan",
                            arguments={"goal": "Edit x.py", "context_summary": "ctx", "steps": ["Write x.py"], "require_review": True},
                        ),
                    )
                )
            if planner_step == 3:
                # Attempt mutating tool during REVIEWING
                return CompletionResponse(
                    tool_calls=(ToolCall(id="p3", name="write_file", arguments={"path": "y.py"}),)
                )
            self.assertIn("blocked during reviewing", req.messages[-1].content)
            return CompletionResponse(
                tool_calls=(ToolCall(id="p4", name="accept_implementation", arguments={"final_response": "Done"}),)
            )

        def on_impl(req: CompletionRequest) -> CompletionResponse:
            return CompletionResponse(
                tool_calls=(ToolCall(id="i1", name="complete_plan", arguments={"summary": "Done"}),)
            )

        def exec_tool(name: str, args: dict[str, Any]) -> str:
            nonlocal executed_mutating
            if name == "write_file":
                executed_mutating += 1
            return "ok"

        orch = Orchestrator(
            planner_spec=planner_spec,
            implementer_spec=impl_spec,
            router=ProviderRouter({"anthropic": CallableAdapter(on_planner), "openai": CallableAdapter(on_impl)}),
            tools=make_tools(),
            tool_executor=exec_tool,
        )
        res = orch.run_turn("Edit x.py")
        self.assertEqual(res.status, OrchestrationStatus.SUCCEEDED)
        self.assertEqual(executed_mutating, 0)
        blocked_events = [e for e in res.events if e.kind == EventKind.TOOL_BLOCKED]
        self.assertEqual(len(blocked_events), 2)

    def test_malformed_tool_json_recovered_on_planner_and_implementer(self) -> None:
        planner_spec, impl_spec = make_specs()
        p_step = 0
        i_step = 0

        def on_planner(req: CompletionRequest) -> CompletionResponse:
            nonlocal p_step
            p_step += 1
            if p_step == 1:
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="p1",
                            name="submit_plan",
                            arguments={},
                            raw_arguments="{broken json",
                            parse_error="Expecting property name",
                        ),
                    )
                )
            self.assertIn("Invalid `submit_plan` JSON", req.messages[-1].content)
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="p2",
                        name="submit_plan",
                        arguments={"goal": "Do it", "context_summary": "ctx", "steps": ["Step 1"]},
                    ),
                )
            )

        def on_impl(req: CompletionRequest) -> CompletionResponse:
            nonlocal i_step
            i_step += 1
            if i_step == 1:
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="i1",
                            name="complete_plan",
                            arguments={},
                            raw_arguments="{bad",
                            parse_error="Invalid JSON",
                        ),
                    )
                )
            self.assertIn("Invalid `complete_plan` JSON", req.messages[-1].content)
            return CompletionResponse(
                tool_calls=(ToolCall(id="i2", name="complete_plan", arguments={"summary": "Recovered"}),)
            )

        orch = Orchestrator(
            planner_spec=planner_spec,
            implementer_spec=impl_spec,
            router=ProviderRouter({"anthropic": CallableAdapter(on_planner), "openai": CallableAdapter(on_impl)}),
            tools=make_tools(),
            tool_executor=lambda n, a: "ok",
            config=OrchestratorConfig(review_policy=ReviewPolicy.ON_ESCALATION),
        )
        res = orch.run_turn("Do it")
        self.assertEqual(res.status, OrchestrationStatus.SUCCEEDED)
        self.assertEqual(res.response, "Recovered")
        recovery_events = [e for e in res.events if e.kind == EventKind.PROTOCOL_RECOVERY]
        self.assertEqual(len(recovery_events), 2)

    def test_implementer_plain_prose_without_control_tool_recovers_to_review(self) -> None:
        planner_spec, impl_spec = make_specs()

        def on_planner(req: CompletionRequest) -> CompletionResponse:
            if req.messages[-1].role == "user":
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="p1",
                            name="submit_plan",
                            arguments={"goal": "Edit", "context_summary": "ctx", "steps": ["Write file"]},
                        ),
                    )
                )
            self.assertIn("protocol_recovered: true", req.messages[-1].content)
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="p2",
                        name="accept_implementation",
                        arguments={"final_response": "Accepted after recovery."},
                    ),
                )
            )

        def on_impl(req: CompletionRequest) -> CompletionResponse:
            # Returns prose with no tool calls
            return CompletionResponse(content="I finished the edit mentally.")

        orch = Orchestrator(
            planner_spec=planner_spec,
            implementer_spec=impl_spec,
            router=ProviderRouter({"anthropic": CallableAdapter(on_planner), "openai": CallableAdapter(on_impl)}),
            tools=make_tools(),
            tool_executor=lambda n, a: "ok",
        )
        res = orch.run_turn("Edit")
        self.assertEqual(res.status, OrchestrationStatus.SUCCEEDED)
        self.assertEqual(res.response, "Accepted after recovery.")
        self.assertTrue(res.reports[0].protocol_recovered)
        self.assertEqual(res.reports[0].status, ImplementerStatus.NEEDS_REVIEW)

    def test_max_implementer_steps_returns_budget_exhausted_to_planner(self) -> None:
        planner_spec, impl_spec = make_specs()

        def on_planner(req: CompletionRequest) -> CompletionResponse:
            if req.messages[-1].role == "user":
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="p1",
                            name="submit_plan",
                            arguments={"goal": "Loop", "context_summary": "ctx", "steps": ["Read"]},
                        ),
                    )
                )
            self.assertIn("status: budget_exhausted", req.messages[-1].content)
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="p2",
                        name="request_user_input",
                        arguments={"question": "Implementer hit step cap; continue?"},
                    ),
                )
            )

        def on_impl(req: CompletionRequest) -> CompletionResponse:
            return CompletionResponse(tool_calls=(ToolCall(id="i", name="read_file", arguments={}),))

        orch = Orchestrator(
            planner_spec=planner_spec,
            implementer_spec=impl_spec,
            router=ProviderRouter({"anthropic": CallableAdapter(on_planner), "openai": CallableAdapter(on_impl)}),
            tools=make_tools(),
            tool_executor=lambda n, a: "data",
            config=OrchestratorConfig(max_implementer_steps=2),
        )
        res = orch.run_turn("Loop")
        self.assertEqual(res.status, OrchestrationStatus.NEEDS_USER_INPUT)
        self.assertEqual(res.reports[0].status, ImplementerStatus.BUDGET_EXHAUSTED)
        self.assertEqual(res.reports[0].telemetry.steps_taken, 2)

    def test_max_review_rounds_blocks_infinite_planner_implementer_bounce(self) -> None:
        planner_spec, impl_spec = make_specs()
        p_calls = 0

        def on_planner(req: CompletionRequest) -> CompletionResponse:
            nonlocal p_calls
            p_calls += 1
            if p_calls <= 3:
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id=f"p{p_calls}",
                            name="submit_plan",
                            arguments={"goal": f"Try {p_calls}", "context_summary": "ctx", "steps": ["Do"], "require_review": True},
                        ),
                    )
                )
            # On final blocked attempt, planner sees TOOL_BLOCKED message and accepts
            self.assertIn("max review rounds were reached", req.messages[-1].content)
            return CompletionResponse(
                tool_calls=(
                    ToolCall(id="p4", name="accept_implementation", arguments={"final_response": "Concluded at cap."}),
                )
            )

        def on_impl(req: CompletionRequest) -> CompletionResponse:
            return CompletionResponse(
                tool_calls=(ToolCall(id="i", name="complete_plan", arguments={"summary": "Done"}),)
            )

        orch = Orchestrator(
            planner_spec=planner_spec,
            implementer_spec=impl_spec,
            router=ProviderRouter({"anthropic": CallableAdapter(on_planner), "openai": CallableAdapter(on_impl)}),
            tools=make_tools(),
            tool_executor=lambda n, a: "ok",
            config=OrchestratorConfig(max_review_rounds=1),
        )
        res = orch.run_turn("Bounce")
        self.assertEqual(res.status, OrchestrationStatus.SUCCEEDED)
        self.assertEqual(res.response, "Concluded at cap.")
        self.assertEqual(len(res.plans), 2)  # initial + 1 review round

    def test_max_planner_steps_returns_limit_reached(self) -> None:
        planner_spec, impl_spec = make_specs()

        def on_planner(req: CompletionRequest) -> CompletionResponse:
            return CompletionResponse(tool_calls=(ToolCall(id="p", name="read_file", arguments={}),))

        orch = Orchestrator(
            planner_spec=planner_spec,
            implementer_spec=impl_spec,
            router=ProviderRouter({"anthropic": CallableAdapter(on_planner), "openai": CallableAdapter(on_planner)}),
            tools=make_tools(),
            tool_executor=lambda n, a: "ok",
            config=OrchestratorConfig(max_planner_steps=2),
        )
        res = orch.run_turn("Read forever")
        self.assertEqual(res.status, OrchestrationStatus.LIMIT_REACHED)

    def test_provider_retry_and_fatal_error_paths(self) -> None:
        planner_spec, impl_spec = make_specs()

        # 1. Retryable implementer error succeeds on retry; non-retryable hands FAILED report to planner.
        impl_attempts = 0

        def on_planner(req: CompletionRequest) -> CompletionResponse:
            if req.messages[-1].role == "user":
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="p1",
                            name="submit_plan",
                            arguments={"goal": "Run", "context_summary": "ctx", "steps": ["Do"]},
                        ),
                    )
                )
            self.assertIn("status: failed", req.messages[-1].content)
            return CompletionResponse(content="Implementer provider failed cleanly; informing user.")

        def on_impl(req: CompletionRequest) -> CompletionResponse:
            nonlocal impl_attempts
            impl_attempts += 1
            if impl_attempts == 1:
                raise ProviderError("openai", "Rate limited", status_code=429, retryable=True)
            raise ProviderError("openai", "Invalid model", status_code=400, retryable=False)

        orch = Orchestrator(
            planner_spec=planner_spec,
            implementer_spec=impl_spec,
            router=ProviderRouter({"anthropic": CallableAdapter(on_planner), "openai": CallableAdapter(on_impl)}),
            tools=make_tools(),
            tool_executor=lambda n, a: "ok",
            config=OrchestratorConfig(max_retries=1),
            sleep_fn=lambda _: None,
        )
        res = orch.run_turn("Go")
        self.assertEqual(impl_attempts, 2)
        self.assertEqual(res.status, OrchestrationStatus.SUCCEEDED)
        self.assertEqual(res.reports[0].status, ImplementerStatus.FAILED)
        self.assertTrue(any(e.kind == EventKind.PROVIDER_ERROR for e in res.events))

        # 2. Planner fatal provider error returns FAILED without crashing
        def on_planner_fail(req: CompletionRequest) -> CompletionResponse:
            raise ProviderError("anthropic", "Auth failed", status_code=401, retryable=False)

        orch_fail = Orchestrator(
            planner_spec=planner_spec,
            implementer_spec=impl_spec,
            router=ProviderRouter({"anthropic": CallableAdapter(on_planner_fail), "openai": CallableAdapter(on_impl)}),
            tools=make_tools(),
            tool_executor=lambda n, a: "ok",
        )
        res_fail = orch_fail.run_turn("Go")
        self.assertEqual(res_fail.status, OrchestrationStatus.FAILED)
        self.assertIn("Auth failed", res_fail.response)
        self.assertTrue(any(e.kind == EventKind.PROVIDER_ERROR for e in res_fail.events))

    def test_multiple_429s_recover_with_retry_after_and_exponential_backoff(self) -> None:
        planner_spec, impl_spec = make_specs()
        impl_attempts = 0
        sleeps: list[float] = []

        def on_planner(req: CompletionRequest) -> CompletionResponse:
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="p1",
                        name="submit_plan",
                        arguments={"goal": "Build", "context_summary": "ctx", "steps": ["Write file"]},
                    ),
                )
            )

        def on_impl(req: CompletionRequest) -> CompletionResponse:
            nonlocal impl_attempts
            impl_attempts += 1
            if impl_attempts == 1:
                raise ProviderError("openai", "HTTP 429", status_code=429, retryable=True, retry_after_s=3.5)
            if impl_attempts == 2:
                raise ProviderError("openai", "HTTP 429", status_code=429, retryable=True)
            return CompletionResponse(
                tool_calls=(ToolCall(id="i1", name="complete_plan", arguments={"summary": "Built cleanly"}),)
            )

        orch = Orchestrator(
            planner_spec=planner_spec,
            implementer_spec=impl_spec,
            router=ProviderRouter({"anthropic": CallableAdapter(on_planner), "openai": CallableAdapter(on_impl)}),
            tools=make_tools(),
            tool_executor=lambda n, a: "ok",
            config=OrchestratorConfig(
                review_policy=ReviewPolicy.ON_ESCALATION,
                retry_base_delay_s=1.0,
                retry_max_delay_s=20.0,
            ),
            sleep_fn=sleeps.append,
        )
        res = orch.run_turn("Build todo CLI")
        self.assertEqual(res.status, OrchestrationStatus.SUCCEEDED)
        self.assertEqual(impl_attempts, 3)
        self.assertEqual(sleeps, [3.5, 2.0])
        retry_events = [
            e for e in res.events if e.kind == EventKind.PROVIDER_ERROR and e.detail.get("will_retry")
        ]
        self.assertEqual(len(retry_events), 2)
        self.assertEqual(retry_events[0].detail["retry_delay_s"], 3.5)
        self.assertEqual(retry_events[1].detail["retry_delay_s"], 2.0)

        # Verify Retry-After parser handles numeric and invalid values cleanly
        self.assertEqual(_parse_retry_after("4.5"), 4.5)
        self.assertIsNone(_parse_retry_after("not-a-date"))
        self.assertIsNone(_parse_retry_after(None))

    def test_planner_review_deduplicates_rereads_and_closes_tools_on_final_step(self) -> None:
        planner_spec, impl_spec = make_specs()
        read_executions: list[str] = []
        review_step = 0
        final_step_tool_names: list[str] = []

        def on_planner(req: CompletionRequest) -> CompletionResponse:
            nonlocal review_step
            if req.messages[-1].role == "user" and len(req.messages) == 1:
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="p0",
                            name="submit_plan",
                            arguments={
                                "goal": "Build todo CLI",
                                "context_summary": "ctx",
                                "steps": ["Write todo.py and tests"],
                                "require_review": True,
                            },
                        ),
                    )
                )

            review_step += 1
            if review_step == 1:
                return CompletionResponse(
                    tool_calls=(ToolCall(id="r1", name="read_file", arguments={"path": "todo.py"}),)
                )
            if review_step == 2:
                # Re-read the exact same file (should be deduplicated without re-executing tool)
                return CompletionResponse(
                    tool_calls=(ToolCall(id="r2", name="read_file", arguments={"path": "todo.py"}),)
                )
            # Final step (step 3 of max_planner_steps=3): workspace tools closed, wrap-up nudge appended
            final_step_tool_names.extend(t.name for t in req.tools)
            self.assertIn("Final step for this reviewing phase", req.messages[-1].content)
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="r3",
                        name="accept_implementation",
                        arguments={"final_response": "Todo CLI verified and accepted."},
                    ),
                )
            )

        def on_impl(req: CompletionRequest) -> CompletionResponse:
            return CompletionResponse(
                tool_calls=(
                    ToolCall(
                        id="i1",
                        name="complete_plan",
                        arguments={"summary": "Built todo-cli", "verification_summary": "6/6 tests pass"},
                    ),
                )
            )

        def exec_tool(name: str, args: dict[str, Any]) -> str:
            if name == "read_file":
                read_executions.append(str(args.get("path")))
                return "def main(): pass"
            return "ok"

        orch = Orchestrator(
            planner_spec=planner_spec,
            implementer_spec=impl_spec,
            router=ProviderRouter({"anthropic": CallableAdapter(on_planner), "openai": CallableAdapter(on_impl)}),
            tools=make_tools(),
            tool_executor=exec_tool,
            config=OrchestratorConfig(max_planner_steps=3),
        )
        res = orch.run_turn("Build a todo CLI")
        self.assertEqual(res.status, OrchestrationStatus.SUCCEEDED)
        self.assertEqual(res.response, "Todo CLI verified and accepted.")
        self.assertEqual(read_executions, ["todo.py"])
        self.assertNotIn("read_file", final_step_tool_names)
        self.assertIn("accept_implementation", final_step_tool_names)
        self.assertTrue(
            any(
                e.kind == EventKind.PROTOCOL_RECOVERY and e.detail.get("reason") == "duplicate_planner_read"
                for e in res.events
            )
        )


if __name__ == "__main__":
    unittest.main()
