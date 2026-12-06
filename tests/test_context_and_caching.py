from __future__ import annotations

import unittest

from orchestrator import (
    AnthropicMessagesAdapter,
    CallableAdapter,
    CompletionRequest,
    CompletionResponse,
    Message,
    ModelSpec,
    OpenAICompatibleAdapter,
    Orchestrator,
    OrchestratorConfig,
    ProviderRouter,
    ReasoningEffort,
    ToolCall,
    ToolDef,
    UsageStats,
)


class TestContextAndCaching(unittest.TestCase):
    def test_planner_lane_prefix_strictly_immutable_across_turns_and_reviews(self) -> None:
        planner_spec = ModelSpec("anthropic", "claude-opus-4-6", ReasoningEffort.HIGH)
        impl_spec = ModelSpec("openai", "gpt-5.4-mini", ReasoningEffort.LOW)
        snapshots: list[tuple[Message, ...]] = []

        def on_planner(req: CompletionRequest) -> CompletionResponse:
            snapshots.append(req.messages)
            if len(req.messages) == 1:
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="p1",
                            name="submit_plan",
                            arguments={
                                "goal": "Edit a.py",
                                "context_summary": "ctx",
                                "steps": ["Write a.py"],
                                "require_review": True,
                            },
                        ),
                    ),
                    provider_state={
                        "provider": "anthropic",
                        "thinking_blocks": [{"type": "thinking", "thinking": "secret planner thought"}],
                    },
                )
            if req.messages[-1].role == "tool":
                return CompletionResponse(
                    tool_calls=(
                        ToolCall(
                            id="p2",
                            name="accept_implementation",
                            arguments={"final_response": "Turn 1 complete."},
                        ),
                    )
                )
            return CompletionResponse(content="Turn 2 answer.")

        impl_requests: list[CompletionRequest] = []

        def on_impl(req: CompletionRequest) -> CompletionResponse:
            impl_requests.append(req)
            return CompletionResponse(
                tool_calls=(ToolCall(id="i1", name="complete_plan", arguments={"summary": "Done"}),)
            )

        orch = Orchestrator(
            planner_spec=planner_spec,
            implementer_spec=impl_spec,
            router=ProviderRouter({"anthropic": CallableAdapter(on_planner), "openai": CallableAdapter(on_impl)}),
            tools=[ToolDef(name="write_file", description="Write", parameters={}, read_only=False)],
            tool_executor=lambda n, a: "ok",
            config=OrchestratorConfig(),
        )
        orch.run_turn("Turn 1 request")
        orch.run_turn("Turn 2 follow-up")

        self.assertEqual(len(snapshots), 3)
        # Prefix from call 0 is identical in call 1 and call 2
        self.assertEqual(snapshots[1][: len(snapshots[0])], snapshots[0])
        self.assertEqual(snapshots[2][: len(snapshots[1])], snapshots[1])
        # Anthropic planner thinking never leaks into ImplementerEpisode
        self.assertEqual(len(impl_requests), 1)
        for msg in impl_requests[0].messages:
            self.assertIsNone(msg.provider_state)
            self.assertNotIn("secret planner thought", msg.content)

    def test_anthropic_adapter_cache_breakpoints_tool_coalescing_and_thinking(self) -> None:
        adapter = AnthropicMessagesAdapter(api_key="test-key")
        spec = ModelSpec("anthropic", "claude-opus-4-6", ReasoningEffort.HIGH, max_output_tokens=4096)
        tools = (
            ToolDef("read_file", "Read", {"type": "object", "properties": {}}, read_only=True),
            ToolDef("submit_plan", "Plan", {"type": "object", "properties": {}}, read_only=True),
        )
        messages = (
            Message(role="user", content="Turn 1"),
            Message(
                role="assistant",
                content="",
                tool_calls=(
                    ToolCall(id="t1", name="read_file", arguments={"path": "a.py"}),
                    ToolCall(id="t2", name="read_file", arguments={"path": "b.py"}),
                ),
                provider_state={
                    "provider": "anthropic",
                    "thinking_blocks": [{"type": "thinking", "thinking": "abc", "signature": "sig1"}],
                },
            ),
            Message(role="tool", tool_call_id="t1", tool_name="read_file", content="A"),
            Message(role="tool", tool_call_id="t2", tool_name="read_file", content="B"),
            # Foreign provider state on an assistant message must NOT be emitted
            Message(
                role="assistant",
                content="Summary",
                provider_state={"provider": "openai", "extra_fields": {"foo": "bar"}},
            ),
            Message(role="user", content="Turn 2"),
        )
        req = CompletionRequest(
            spec=spec,
            system_prompt="Sys",
            messages=messages,
            tools=tools,
            cache_breakpoints=(0, 3, 5),  # 3 passed -> adapter caps to 2 message breakpoints
        )
        payload = adapter.build_payload(req)

        # Thinking budget = 10000 => max_tokens > 10000
        self.assertEqual(payload["thinking"], {"type": "enabled", "budget_tokens": 10000})
        self.assertGreater(payload["max_tokens"], 10000)

        # Consecutive tool messages coalesced into a single user message with 2 tool_result blocks
        wire_msgs = payload["messages"]
        self.assertEqual([m["role"] for m in wire_msgs], ["user", "assistant", "user", "assistant", "user"])
        self.assertEqual(len(wire_msgs[2]["content"]), 2)
        self.assertEqual(wire_msgs[2]["content"][0]["type"], "tool_result")
        self.assertEqual(wire_msgs[2]["content"][1]["type"], "tool_result")

        # Thinking blocks replayed only for anthropic provider_state
        self.assertEqual(wire_msgs[1]["content"][0]["type"], "thinking")
        self.assertEqual(wire_msgs[3]["content"], [{"type": "text", "text": "Summary"}])

        # Total cache_control markers across system + tools + messages <= 4
        cc_count = 0
        cc_count += sum(1 for b in payload["system"] if "cache_control" in b)
        cc_count += sum(1 for t in payload["tools"] if "cache_control" in t)
        for m in wire_msgs:
            cc_count += sum(1 for b in m["content"] if "cache_control" in b)
        self.assertLessEqual(cc_count, 4)

        # Parse response including cache_read_input_tokens and tool_use
        parsed = adapter.parse_response(
            {
                "content": [
                    {"type": "thinking", "thinking": "12345678", "signature": "sig2"},
                    {"type": "text", "text": "Here is the plan."},
                    {"type": "tool_use", "id": "tu_1", "name": "submit_plan", "input": {"goal": "g"}},
                ],
                "usage": {
                    "input_tokens": 50,
                    "cache_read_input_tokens": 900,
                    "cache_creation_input_tokens": 100,
                    "output_tokens": 45,
                },
                "stop_reason": "tool_use",
            },
            spec,
        )
        self.assertEqual(parsed.usage.input_tokens, 1050)
        self.assertEqual(parsed.usage.cached_input_tokens, 900)
        self.assertEqual(parsed.usage.reasoning_tokens, 2)
        self.assertEqual(parsed.tool_calls[0].arguments, {"goal": "g"})
        self.assertEqual(parsed.provider_state["provider"], "anthropic")

    def test_openai_adapter_strips_foreign_state_and_handles_invalid_tool_json(self) -> None:
        adapter = OpenAICompatibleAdapter(api_key="test-key", provider_name="openai")
        spec = ModelSpec("openai", "gpt-5.4-mini", ReasoningEffort.LOW)
        req = CompletionRequest(
            spec=spec,
            system_prompt="Impl sys",
            messages=(
                Message(role="user", content="Do task"),
                Message(
                    role="assistant",
                    content="Working",
                    provider_state={
                        "provider": "anthropic",
                        "thinking_blocks": [{"type": "thinking", "thinking": "foreign"}],
                    },
                ),
            ),
            tools=(ToolDef("write_file", "Write", {"type": "object", "properties": {}}),),
        )
        payload = adapter.build_payload(req)
        self.assertEqual(payload["reasoning_effort"], "low")
        # Ensure foreign thinking_blocks are never placed in OpenAI payload
        self.assertNotIn("thinking_blocks", str(payload))

        parsed = adapter.parse_response(
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "write_file", "arguments": "{bad_json"},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 300,
                    "prompt_tokens_details": {"cached_tokens": 200},
                    "completion_tokens": 40,
                    "completion_tokens_details": {"reasoning_tokens": 12},
                },
            },
            spec,
        )
        self.assertEqual(parsed.usage.input_tokens, 300)
        self.assertEqual(parsed.usage.cached_input_tokens, 200)
        self.assertEqual(parsed.usage.reasoning_tokens, 12)
        self.assertEqual(len(parsed.tool_calls), 1)
        self.assertIsNotNone(parsed.tool_calls[0].parse_error)
        self.assertEqual(parsed.tool_calls[0].raw_arguments, "{bad_json")


if __name__ == "__main__":
    unittest.main()
