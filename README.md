# Orchestrator

A small, zero-dependency Python foundation for **Planner + Implementer** model orchestration across different providers and reasoning budgets.

## Design Highlights

- **Dual Append-Only Context Lanes:**
  - `PlannerLane` stays owned by the planner model across planning, reviews, and follow-up turns without mutating earlier messages—preserving the planner's own prompt-cache prefix.
  - `ImplementerEpisode` isolates noisy intermediate tool executions per task, passing only a compact `ImplementerReport` + orchestrator-recorded `ExecutionTelemetry` back to the planner.
- **No Shared Cross-Provider Cache Assumptions:** Provider-specific reasoning state (such as Anthropic `thinking` blocks) stays strictly scoped to its originating provider and is stripped by other adapters.
- **Adaptive Episode Continuation (`fresh` vs. `continue`):** When the planner steps back in, it can continue the active implementer episode (`ResumeMode.CONTINUE`) to keep the implementer's warm prefix cache when using the same model within `max_episode_tokens`, or start fresh (`ResumeMode.FRESH`).
- **Built-in Guardrails:** Blocks mutating tools during planning/reviewing, recovers from malformed tool JSON or missing control calls, and enforces `max_planner_steps`, `max_implementer_steps`, and `max_review_rounds`. A reply that was cut off by its output limit, or a "done" without a single tool call, is not reported as success.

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

`ModelSpec.max_output_tokens` is room for the visible answer; room for thinking is added by reasoning effort. Replies are not streamed, so the adapters wait up to 10 minutes for one (`timeout_s`).

## Hermes

[`hermes-plugin/`](hermes-plugin/README.md) is a prototype that puts Orchestrator in Hermes's
model picker. The older command-line bridge below is separate.

## Hermes bridge (experimental)

The core remains independent of Hermes. The separately packaged `integrations` bridge
runs as **a separate process**, not a Hermes `/model` option, plugin, or chat-session
continuation. It uses Hermes internals, which can change; it does not reproduce the
native agent loop, all Hermes tools, fallback chains, or every provider transport.
Only direct OpenAI-compatible chat-completions and Anthropic Messages transports
are implemented. In particular Codex app-server / Responses modes are not supported.
A readiness report is not a live model test and a live turn can incur provider costs.

Install using the *same Python environment as the existing Hermes installation*,
so its dependencies and Hermes's own Python modules are available. Releases up to 0.19
(`model_tools.py`) and newer ones (`tools/calls.py`) both work:

```sh
# Termux / Linux, from this repository; replace with your Hermes Python if needed
python -m pip install .
export HERMES_AGENT_ROOT="$HOME/hermes-agent"  # directory containing tools/calls.py or model_tools.py
# HERMES_HOME may already identify the intended Hermes profile.
hermes-orchestrator --allow-default-home --toolsets file,terminal --dry-run
hermes-orchestrator --allow-default-home --status
hermes-orchestrator --allow-default-home "Describe the task here"
```

If Hermes uses its own venv, use that venv's `python -m pip install .` and its
`hermes-orchestrator` executable. No separate Hermes installation is created.
`--hermes-root` and `--hermes-home` override `HERMES_AGENT_ROOT` and `HERMES_HOME`;
without a root, `~/hermes-agent` and `~/.hermes/hermes-agent` are checked. The
default home `~/.hermes` requires `--allow-default-home`; for a profile pass its
existing `HERMES_HOME` or `--hermes-home`. Paths must already exist. Use an isolated
home for experimentation if you do not want to use an existing profile's configuration.
The bridge reads that home's Hermes config, including optional `orchestrator.planner`,
`orchestrator.implementer`, `orchestrator.toolsets`, and `orchestrator.review_policy`;
CLI flags can override model/provider/effort. Do not put credentials in commands.
`--status` resolves providers through Hermes and may execute Hermes's provider setup or
migration logic; it does not send an orchestrator model request.

A live turn asks before it runs a command Hermes considers dangerous, as Hermes itself does,
and your Hermes `approvals` settings apply. With nobody there to answer, such as a prompt
piped in from a script, the command is refused.

The dry run makes no model requests: scripted responses drive real Hermes file,
patch and terminal tools. It needs a POSIX-like terminal with `mktemp` and `python3`,
and file + terminal toolsets. It atomically creates a unique directory inside the
**terminal backend's** temporary directory and prints its location. It never deletes
it, including on failure; inspect and remove that exact directory manually when done.
Local backend tools run with the invoking user's permissions; Docker/SSH paths belong
to that backend and must be reachable by its file tools too. `--keep-artifacts` is a
compatibility no-op because artifacts are always retained. Termux and phone behavior
have not been verified by this project change.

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
