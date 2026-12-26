# Orchestrator in the Hermes model picker (prototype)

Adds **Orchestrator** to Hermes's model list. One model plans, another does the work, each with
its own provider and reasoning level. Hermes still runs the agent loop, tools and approvals.

## Install

Copy `model-providers/orchestrator/` to `$HERMES_HOME/plugins/model-providers/orchestrator/`,
then run `hermes model`, pick **One model plans, another executes** and answer the prompts.
In a chat, `/model` lists it as **Orchestrator** with one model, `default`.
Restart a running gateway after installing or updating (`hermes gateway stop`).

The same settings by hand, in `config.yaml`:

```yaml
orchestrator:
  planner:     {provider: openrouter, model: "<model>", reasoning_effort: high}
  implementer: {provider: nous, model: "<model>", reasoning_effort: low}
  review: true   # the planner checks the finished work once
```

## How it works

Hermes sends each model request to the plugin, which picks who answers. Until the current turn has
a plan, the planner does, with read-only tools. Its plan is written into the reply, and the
implementer takes over the tool loop. With `review`, the planner judges the result once and can
send it back once. A request with no tools (chat titles, summaries) goes to the implementer.

## Limits

- Uses two Hermes internals (`agent.auxiliary_client`, `hermes_cli.moa_cmd`), so an update can
  break it. The public plugin API has no way to call another model with tools.
- Hermes's token and cost display counts only the last model call of a request.
- A failed slot is reported, never swapped for another model.
- Messages Hermes injects as the user in the middle of a turn would start a new plan.
- `hermes model` asks once more for a reasoning effort at the end; the two levels you set per
  role are the ones used.

## Tested

2026-12-26, Linux, Hermes `fa0f875` (1.0.6), free models only:
`upstage/solar-mini-4-5:free` (Nous) and `nvidia/nemotron-3.5-lightning:free` (OpenRouter),
in both roles, on a small bug fix checked by a test the models didn't see. Also the `/model`
picker and the `hermes model` prompts. Not run: desktop app, gateway chats such as Telegram,
Windows, long tasks, context compression, delegation.
