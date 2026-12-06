import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from integrations.hermes import (
    DryRunScriptedAdapter,
    HermesCheckout,
    HermesProviderRouter,
    HermesToolRuntime,
    RoleRuntimeStatus,
    detect_hermes_tool_error,
    resolve_hermes_role_runtime,
    schema_to_tool_def,
)
from orchestrator.engine import Orchestrator
from orchestrator.providers import CompletionRequest, CompletionResponse
from orchestrator.types import (
    Message,
    ModelSpec,
    OrchestrationStatus,
    OrchestratorConfig,
    ReasoningEffort,
    ReviewPolicy,
    ToolExecutionResult,
    UsageStats,
)


def _make_fake_hermes_dirs(base: Path) -> tuple[Path, Path]:
    root = base / "hermes-agent"
    home = base / "home"
    (root / "tools").mkdir(parents=True)
    (root / "tools" / "calls.py").write_text("# stub\n", encoding="utf-8")
    home.mkdir(parents=True)
    return root, home


class HermesIntegrationTests(unittest.TestCase):
    def test_checkout_refuses_default_host_home(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = _make_fake_hermes_dirs(Path(tmp))
            default_home = Path.home() / ".hermes"
            with self.assertRaises(ValueError):
                HermesCheckout.from_paths(root, default_home)

    def test_schema_conversion_and_error_detection(self) -> None:
        read_td = schema_to_tool_def(
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        )
        term_td = schema_to_tool_def(
            {
                "type": "function",
                "function": {
                    "name": "terminal",
                    "description": "Run a shell command",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
                },
            }
        )
        self.assertIsNotNone(read_td)
        self.assertIsNotNone(term_td)
        assert read_td is not None and term_td is not None
        self.assertTrue(read_td.read_only)
        self.assertFalse(term_td.read_only)

        self.assertTrue(detect_hermes_tool_error('{"error": "file not found"}'))
        self.assertTrue(detect_hermes_tool_error('{"exit_code": 2, "output": "fail"}'))
        self.assertTrue(detect_hermes_tool_error('{"ok": false}'))
        self.assertTrue(detect_hermes_tool_error("Error: permission denied"))
        self.assertFalse(detect_hermes_tool_error('{"exit_code": 0, "output": "OK"}'))
        self.assertFalse(detect_hermes_tool_error("1: hello world"))

    def test_tool_runtime_filters_loop_tools_and_forwards_task_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, home = _make_fake_hermes_dirs(Path(tmp))
            checkout = HermesCheckout.from_paths(root, home)
            old_home = os.environ.get("HERMES_HOME")
            old_path = list(sys.path)
            try:
                fake_schemas = [
                    {"type": "function", "function": {"name": "read_file", "description": "r", "parameters": {}}},
                    {"type": "function", "function": {"name": "write_file", "description": "w", "parameters": {}}},
                    {"type": "function", "function": {"name": "terminal", "description": "t", "parameters": {}}},
                    {"type": "function", "function": {"name": "todo_list", "description": "loop", "parameters": {}}},
                    {"type": "function", "function": {"name": "delegate_task", "description": "loop", "parameters": {}}},
                    {"type": "function", "function": {"name": "tool_search", "description": "bridge", "parameters": {}}},
                ]
                captured_calls: list[dict] = []

                def fake_handle_call(name, args, **kwargs):
                    captured_calls.append({"name": name, "args": args, "kwargs": kwargs})
                    if name == "terminal":
                        return json.dumps({"exit_code": 1, "output": "boom"})
                    return json.dumps({"content": "ok"})

                runtime = HermesToolRuntime(
                    checkout,
                    task_id="docker-probe",
                    schemas_fn=lambda **kw: fake_schemas,
                    handle_call_fn=fake_handle_call,
                )
                self.assertEqual(runtime.tool_names, ("read_file", "write_file", "terminal"))

                res_ok = runtime.execute("read_file", {"path": "/workspace/a.txt"})
                self.assertFalse(res_ok.is_error)
                self.assertEqual(captured_calls[0]["kwargs"]["task_id"], "docker-probe")

                res_fail = runtime.execute("terminal", {"command": "false"})
                self.assertTrue(res_fail.is_error)
            finally:
                if old_home is None:
                    os.environ.pop("HERMES_HOME", None)
                else:
                    os.environ["HERMES_HOME"] = old_home
                sys.path[:] = old_path

    def test_role_runtime_readiness_and_secret_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, home = _make_fake_hermes_dirs(Path(tmp))
            checkout = HermesCheckout.from_paths(root, home)
            old_home = os.environ.get("HERMES_HOME")
            old_path = list(sys.path)
            try:
                placeholder = resolve_hermes_role_runtime(
                    checkout,
                    role="planner",
                    spec=ModelSpec(provider="custom", model="copilot-desktop"),
                    runtime_resolver=lambda **kw: {
                        "provider": "custom",
                        "api_mode": "chat_completions",
                        "base_url": "http://127.0.0.1:18765/v1",
                        "api_key": "local-placeholder",
                        "source": "config",
                    },
                )
                self.assertFalse(placeholder.ready)
                self.assertTrue(placeholder.is_local_bridge)

                ready_status = resolve_hermes_role_runtime(
                    checkout,
                    role="planner",
                    spec=ModelSpec(provider="anthropic", model="claude-opus-4-6", reasoning_effort=ReasoningEffort.HIGH),
                    runtime_resolver=lambda **kw: {
                        "provider": "anthropic",
                        "api_mode": "anthropic_messages",
                        "base_url": "https://api.anthropic.com",
                        "api_key": "sk-ant-super-secret-token",
                        "source": "env",
                    },
                )
                self.assertTrue(ready_status.ready)
                self.assertNotIn("sk-ant-super-secret-token", repr(ready_status))
            finally:
                if old_home is None:
                    os.environ.pop("HERMES_HOME", None)
                else:
                    os.environ["HERMES_HOME"] = old_home
                sys.path[:] = old_path

    def test_provider_router_distinguishes_models_sharing_provider_name(self) -> None:
        class _StubAdapter:
            def __init__(self, label: str) -> None:
                self.label = label

            def complete(self, request: CompletionRequest) -> CompletionResponse:
                return CompletionResponse(content=self.label, usage=UsageStats(input_tokens=1, output_tokens=1))

        router = HermesProviderRouter(
            by_pair={
                ("custom", "planner-model"): _StubAdapter("planner-route"),
                ("custom", "impl-model"): _StubAdapter("impl-route"),
            }
        )
        r1 = router.complete(
            CompletionRequest(
                spec=ModelSpec(provider="custom", model="planner-model"),
                system_prompt="s",
                messages=(Message(role="user", content="hi"),),
            )
        )
        r2 = router.complete(
            CompletionRequest(
                spec=ModelSpec(provider="custom", model="impl-model"),
                system_prompt="s",
                messages=(Message(role="user", content="hi"),),
            )
        )
        self.assertEqual(r1.content, "planner-route")
        self.assertEqual(r2.content, "impl-route")

    def test_dry_run_driver_completes_two_round_fix_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, home = _make_fake_hermes_dirs(Path(tmp))
            checkout = HermesCheckout.from_paths(root, home)
            old_home = os.environ.get("HERMES_HOME")
            old_path = list(sys.path)
            try:
                fake_schemas = [
                    {"type": "function", "function": {"name": "write_file", "description": "w", "parameters": {}}},
                    {"type": "function", "function": {"name": "patch", "description": "p", "parameters": {}}},
                    {"type": "function", "function": {"name": "read_file", "description": "r", "parameters": {}}},
                    {"type": "function", "function": {"name": "terminal", "description": "t", "parameters": {}}},
                ]
                files: dict[str, str] = {}

                def fake_handle(name, args, **kwargs):
                    if name == "write_file":
                        files[args["path"]] = args["content"]
                        return json.dumps({"ok": True})
                    if name == "patch":
                        files[args["path"]] = files[args["path"]].replace(args["old_string"], args["new_string"])
                        return json.dumps({"ok": True})
                    if name == "read_file":
                        return json.dumps({"content": files[args["path"]]})
                    if name == "terminal":
                        calc_src = files.get("/workspace/_orch_dry_run/calc.py", "")
                        if "a + b" in calc_src:
                            return json.dumps({"exit_code": 0, "output": "Ran 1 test\n\nOK"})
                        return json.dumps({"exit_code": 1, "output": "AssertionError: -1 != 5"})
                    return json.dumps({"error": f"unknown tool {name}"})

                runtime = HermesToolRuntime(
                    checkout,
                    schemas_fn=lambda **kw: fake_schemas,
                    handle_call_fn=fake_handle,
                )
                driver = DryRunScriptedAdapter()
                orch = Orchestrator(
                    planner_spec=ModelSpec(provider="dryrun-planner", model="p", reasoning_effort=ReasoningEffort.HIGH),
                    implementer_spec=ModelSpec(provider="dryrun-impl", model="i", reasoning_effort=ReasoningEffort.LOW),
                    router=HermesProviderRouter(
                        by_provider={"dryrun-planner": driver, "dryrun-impl": driver}
                    ),
                    tools=runtime.tools,
                    tool_executor=runtime.execute,
                    config=OrchestratorConfig(review_policy=ReviewPolicy.SMART),
                )
                result = orch.run_turn("Test dry run")
                self.assertEqual(result.status, OrchestrationStatus.SUCCEEDED)
                self.assertEqual(result.usage.handoffs_to_implementer, 2)
                self.assertEqual(result.usage.handoffs_to_planner, 2)
                self.assertIn("return a + b", files["/workspace/_orch_dry_run/calc.py"])
            finally:
                if old_home is None:
                    os.environ.pop("HERMES_HOME", None)
                else:
                    os.environ["HERMES_HOME"] = old_home
                sys.path[:] = old_path


if __name__ == "__main__":
    unittest.main()
