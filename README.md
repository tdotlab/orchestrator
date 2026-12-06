# HermesOrchestrator

A small, zero-dependency Python foundation for **Planner + Implementer** model orchestration across different providers and reasoning budgets.

## Design Highlights

- **Dual Append-Only Context Lanes:**
  - `PlannerLane` stays owned by the planner model across planning, reviews, and follow-up turns without mutating earlier messages—preserving the planner's own prompt-cache prefix.
  - `ImplementerEpisode` isolates noisy intermediate tool executions per task, passing only a compact `ImplementerReport` + orchestrator-recorded `ExecutionTelemetry` back to the planner.
- **No Shared Cross-Provider Cache Assumptions:** Provider-specific reasoning state (such as Anthropic `thinking` blocks) stays strictly scoped to its originating provider and is stripped by other adapters.
- **Adaptive Episode Continuation (`fresh` vs. `continue`):** When the planner steps back in, it can continue the active implementer episode (`ResumeMode.CONTINUE`) to keep the implementer's warm prefix cache when using the same model within `max_episode_tokens`, or start fresh (`ResumeMode.FRESH`).
- **Built-in Guardrails:** Blocks mutating tools during planning/reviewing, recovers from malformed tool JSON or missing control calls, and enforces `max_planner_steps`, `max_implementer_steps`, and `max_review_rounds`.

## Run the Demo & Tests

```powershell
python -m examples.minimal_demo
python -m unittest discover -s tests -v
```

To run the demo against live APIs:

```powershell
$env:ANTHROPIC_API_KEY="..."
$env:OPENAI_API_KEY="..."
python -m examples.minimal_demo --live
```

## Plugging into an Existing Agent

```python
from orchestrator import (
    AnthropicMessagesAdapter, ModelSpec, OpenAICompatibleAdapter,
    Orchestrator, ProviderRouter, ReasoningEffort, ToolDef, format_event,
)

router = ProviderRouter({
    "anthropic": AnthropicMessagesAdapter(api_key=ANTHROPIC_KEY),
    "openrouter": OpenAICompatibleAdapter(
        api_key=OPENROUTER_KEY, base_url="https://openrouter.ai/api/v1", provider_name="openrouter"
    ),
})

orch = Orchestrator(
    planner_spec=ModelSpec("anthropic", "claude-opus-4-6", ReasoningEffort.HIGH),
    implementer_spec=ModelSpec("openrouter", "openai/gpt-5.4-mini", ReasoningEffort.LOW),
    router=router,
    tools=[ToolDef("read_file", "...", {...}, read_only=True), ToolDef("write_file", "...", {...})],
    tool_executor=my_tool_dispatcher,
    on_event=lambda ev: print(format_event(ev)),
)
result = orch.run_turn("Refactor pricing.py and verify tests.")
```
