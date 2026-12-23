"""Regressions for faults that lost work, ran commands unasked or reported success too early."""

from __future__ import annotations

import contextlib
import http.server
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from integrations import hermes, hermes_cli
from orchestrator import (
    AnthropicMessagesAdapter,
    CallableAdapter,
    CompletionRequest,
    CompletionResponse,
    ImplementerStatus,
    Message,
    ModelSpec,
    OpenAICompatibleAdapter,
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

PLANNER = ModelSpec("anthropic", "claude-opus-4-6", ReasoningEffort.HIGH)
IMPLEMENTER = ModelSpec("openai", "gpt-5.4-mini", ReasoningEffort.LOW)
PLAN = {"goal": "g", "context_summary": "c", "steps": ["edit a.py"]}


def call(name, arguments, call_id="c1"):
    return CompletionResponse(tool_calls=(ToolCall(id=call_id, name=name, arguments=arguments),))


def build(planner, implementer, execute=lambda name, args: "ok", **config):
    return Orchestrator(
        PLANNER,
        IMPLEMENTER,
        ProviderRouter({"anthropic": CallableAdapter(planner), "openai": CallableAdapter(implementer)}),
        [ToolDef("write_file", "w", {}), ToolDef("read_file", "r", {}, read_only=True)],
        execute,
        config=OrchestratorConfig(**config),
    )


def unanswered(lane):
    waiting = set()
    for msg in lane.messages:
        waiting.update(tc.id for tc in msg.tool_calls)
        if msg.role == "tool":
            waiting.discard(msg.tool_call_id)
    return waiting


def request(spec, *messages, **kw):
    return CompletionRequest(spec, "sys", messages or (Message("user", "hi"),), **kw)


class EngineTests(unittest.TestCase):
    def test_interrupted_turn_leaves_a_history_the_next_turn_can_send(self):
        for stop in (KeyboardInterrupt, RuntimeError):
            with self.subTest(stop=stop.__name__):
                broken = [True]

                def implementer(req):
                    if broken:
                        broken.clear()
                        raise stop()
                    return call("complete_plan", {"summary": "done"}, "i1")

                asked = []

                def planner(req):
                    asked.append(req)
                    return call("submit_plan", PLAN, "p1") if len(asked) == 1 else CompletionResponse("fine")

                orch = build(planner, implementer)
                with self.assertRaises(stop):
                    orch.run_turn("do it")
                self.assertEqual(unanswered(orch.planner_lane), set())
                self.assertEqual(orch.run_turn("and now?").response, "fine")
                results = [m for m in asked[-1].messages if m.role == "tool"]
                self.assertIn("interrupted", results[-1].content)

    def test_done_without_a_single_tool_call_goes_to_review(self):
        def planner(req):
            if req.messages[-1].role == "user":
                return call("submit_plan", PLAN, "p1")
            return call("request_user_input", {"question": "Nothing was changed. Retry?"}, "p2")

        orch = build(planner, lambda req: call("complete_plan", {"summary": "Edited a.py", "changes_made": ["a.py"]}))
        result = orch.run_turn("edit a.py")
        self.assertEqual(result.status, OrchestrationStatus.NEEDS_USER_INPUT)

    def test_planner_reply_that_was_cut_off_is_not_success(self):
        for text in ("The answer is", ""):
            for reason in ("max_tokens", "length"):
                with self.subTest(text=text, reason=reason):
                    orch = build(lambda req: CompletionResponse(text, stop_reason=reason), None)
                    result = orch.run_turn("q")
                    self.assertEqual(result.status, OrchestrationStatus.LIMIT_REACHED)
                    self.assertIn("cut off", result.response)
                    self.assertTrue(result.response.startswith(text))

    def test_implementer_reply_that_was_cut_off_is_reviewed_under_every_policy(self):
        steps = []

        def implementer(req):
            steps.append(1)
            if len(steps) == 1:
                return call("write_file", {"path": "a.py"}, "i1")
            return CompletionResponse("Next I will", stop_reason="length")

        def planner(req):
            if req.messages[-1].role == "user":
                return call("submit_plan", PLAN, "p1")
            return call("accept_implementation", {"final_response": "reviewed"}, "p2")

        result = build(planner, implementer, review_policy=ReviewPolicy.ON_ESCALATION).run_turn("go")
        self.assertEqual(result.reports[0].status, ImplementerStatus.BUDGET_EXHAUSTED)
        self.assertEqual(result.response, "reviewed")

    def test_planner_tool_list_is_the_same_while_planning_and_reviewing(self):
        # Tools come before the messages in the prompt, so a changed list empties the cache.
        listed = []

        def planner(req):
            listed.append([t.name for t in req.tools])
            if len(listed) == 1:
                return call("submit_plan", {**PLAN, "require_review": True}, "p1")
            return call("accept_implementation", {"final_response": "ok"}, "p2")

        build(planner, lambda req: call("complete_plan", {"summary": "s"}), max_review_rounds=0).run_turn("go")
        self.assertEqual(listed[0], listed[1])

    def test_accept_is_still_turned_down_while_planning(self):
        replies = [call("accept_implementation", {"final_response": "x"}, "p1"), CompletionResponse("answer")]
        self.assertEqual(build(lambda req: replies.pop(0), None).run_turn("q").response, "answer")

    def test_a_single_verification_string_is_kept(self):
        seen = []

        def implementer(req):
            seen.append(req.messages[0].content)
            return call("complete_plan", {"summary": "s", "verification_summary": "v"})

        def planner(req):
            if req.messages[-1].role == "user":
                return call("submit_plan", {**PLAN, "verification": "run the tests"}, "p1")
            return CompletionResponse("ok")

        build(planner, implementer).run_turn("go")
        self.assertIn("  - run the tests", seen[0])

    def test_blank_message_is_refused_before_it_enters_the_history(self):
        orch = build(lambda req: CompletionResponse("x"), None)
        with self.assertRaises(ValueError):
            orch.run_turn("  ")
        self.assertEqual(orch.planner_lane.messages, ())


class _Server:
    """A local stand-in for a provider. No request leaves the machine."""

    def __init__(self, respond):
        class Handler(http.server.BaseHTTPRequestHandler):
            def _any(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append((self.command, self.headers.get("Authorization")))
                respond(self)

            do_POST = do_GET = _any

            def log_message(self, *args):
                pass

        seen = self.seen = []
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"

    def __enter__(self):
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()


def _send(handler, status, body=b"{}", **headers):
    handler.send_response(status)
    for key, value in headers.items():
        handler.send_header(key, value)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class TransportTests(unittest.TestCase):
    def fail(self, respond):  # noqa: A003 - reads as "the call fails with"
        with _Server(respond) as server:
            with self.assertRaises(ProviderError) as caught:
                OpenAICompatibleAdapter("key", server.url, timeout_s=5).complete(request(IMPLEMENTER))
        return caught.exception

    def test_dropped_connections_can_be_retried(self):
        def cut_short(handler):
            handler.send_response(200)
            handler.send_header("Content-Length", "500")
            handler.end_headers()
            handler.wfile.write(b'{"choices"')

        for name, respond in (("no reply", lambda h: h.connection.close()), ("half a reply", cut_short)):
            with self.subTest(name):
                self.assertTrue(self.fail(respond).retryable)

    def test_overloaded_is_retried(self):
        self.assertTrue(self.fail(lambda h: _send(h, 529)).retryable)

    def test_reply_that_is_not_an_object_is_a_provider_error(self):
        self.assertFalse(self.fail(lambda h: _send(h, 200, b"[]")).retryable)

    def test_the_key_is_not_sent_on_to_a_redirect(self):
        with _Server(lambda h: _send(h, 200)) as other:
            self.fail(lambda h: _send(h, 302, Location=other.url))
            self.assertEqual(other.seen, [])

    def test_error_in_a_200_reply_keeps_its_message(self):
        adapter = OpenAICompatibleAdapter("key", provider_name="openrouter")
        with self.assertRaises(ProviderError) as caught:
            adapter.parse_response({"error": {"message": "Upstream is busy", "code": 429}}, IMPLEMENTER)
        self.assertIn("Upstream is busy", caught.exception.message)
        self.assertTrue(caught.exception.retryable)

    def test_refusals_are_failures_and_not_answers(self):
        with self.assertRaises(ProviderError):
            AnthropicMessagesAdapter().parse_response({"content": [], "stop_reason": "refusal"}, PLANNER)
        with self.assertRaises(ProviderError):
            OpenAICompatibleAdapter().parse_response(
                {"choices": [{"message": {"content": "I"}, "finish_reason": "content_filter"}]}, IMPLEMENTER
            )

    def test_waits_long_enough_for_a_reply_that_is_not_streamed(self):
        self.assertGreaterEqual(OpenAICompatibleAdapter().timeout_s, 300)
        self.assertGreaterEqual(AnthropicMessagesAdapter().timeout_s, 300)


class AnthropicPayloadTests(unittest.TestCase):
    adapter = AnthropicMessagesAdapter("key")

    def payload(self, model, effort=ReasoningEffort.HIGH, *messages, **kw):
        return self.adapter.build_payload(request(ModelSpec("anthropic", model, effort, **kw), *messages))

    def test_thinking_is_asked_for_the_way_each_model_takes_it(self):
        for model in ("claude-opus-4-6", "claude-sonnet-4-20250514", "claude-haiku-4-5",
                      "claude-3-7-sonnet-20250219", "anthropic/claude-opus-4.1", "us.anthropic.claude-sonnet-4-5-v1:0"):
            with self.subTest(model):
                self.assertEqual(self.payload(model)["thinking"], {"type": "enabled", "budget_tokens": 10000})
        for model in ("claude-opus-4-7", "claude-opus-4-8", "claude-sonnet-5", "claude-haiku-5-5",
                      "claude-fable-5", "claude-opus-10-1"):
            with self.subTest(model):
                payload = self.payload(model, temperature=0.2)
                self.assertEqual(payload["thinking"], {"type": "adaptive"})
                self.assertEqual(payload["output_config"], {"effort": "high"})
                self.assertNotIn("temperature", payload)
                self.assertNotIn("temperature", self.payload(model, ReasoningEffort.NONE, temperature=0.2))

    def test_thinking_does_not_eat_the_room_for_the_answer(self):
        payload = self.payload("claude-opus-4-6", max_output_tokens=4096)
        self.assertEqual(payload["max_tokens"] - payload["thinking"]["budget_tokens"], 4096)
        spec = ModelSpec("openai", "m", ReasoningEffort.HIGH, max_output_tokens=4096)
        self.assertGreater(OpenAICompatibleAdapter().build_payload(request(spec))["max_completion_tokens"], 8192)

    def test_empty_replies_are_left_out(self):
        thinking = {"provider": "anthropic", "thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "s"}]}
        spec = ModelSpec("anthropic", "claude-opus-4-6")
        payload = self.adapter.build_payload(
            CompletionRequest(
                spec, "sys",
                (Message("user", "a"), Message("assistant", ""), Message("user", "b"),
                 Message("assistant", "", provider_state=thinking), Message("user", "c")),
                cache_breakpoints=(1, 3),
            )
        )
        self.assertEqual([m["role"] for m in payload["messages"]], ["user"])
        self.assertEqual([b["text"] for b in payload["messages"][0]["content"]], ["a", "b", "c"])

    def test_interleaved_thinking_is_replayed_as_it_arrived(self):
        content = [
            {"type": "thinking", "thinking": "one", "signature": "s1"},
            {"type": "text", "text": "Reading."},
            {"type": "thinking", "thinking": "two", "signature": "s2"},
            {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a"}},
        ]
        reply = self.adapter.parse_response({"content": content, "stop_reason": "tool_use"}, PLANNER)
        turn = Message("assistant", reply.content, reply.tool_calls, provider_state=reply.provider_state)
        payload = self.payload("claude-opus-4-8", ReasoningEffort.HIGH, Message("user", "x"), turn,
                               Message("tool", "A", tool_call_id="t1"))
        self.assertEqual(payload["messages"][1]["content"], content)

    def test_tool_call_cut_off_halfway_is_not_run(self):
        reply = self.adapter.parse_response(
            {"stop_reason": "max_tokens", "content": [
                {"type": "tool_use", "id": "t1", "name": "write_file", "input": {"path": "a", "content": "half"}}]},
            PLANNER,
        )
        self.assertIn("cut off", reply.tool_calls[0].parse_error)


class OpenAIPayloadTests(unittest.TestCase):
    def test_broken_arguments_are_not_sent_back(self):
        turn = Message("assistant", tool_calls=(
            ToolCall("a", "x", {}, raw_arguments="{bad", parse_error="bad"), ToolCall("b", "x", {}, raw_arguments="")))
        payload = OpenAICompatibleAdapter().build_payload(request(IMPLEMENTER, Message("user", "x"), turn))
        self.assertEqual([t["function"]["arguments"] for t in payload["messages"][2]["tool_calls"]], ["{}", "{}"])

    def test_calls_without_an_id_get_one_each(self):
        raw = {"function": {"name": "read_file", "arguments": "{}"}}
        reply = OpenAICompatibleAdapter().parse_response(
            {"choices": [{"message": {"tool_calls": [raw, raw]}}]}, IMPLEMENTER)
        self.assertEqual(len({tc.id for tc in reply.tool_calls} - {""}), 2)


class HermesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.home = Path(tmp.name) / "src", Path(tmp.name) / "home"
        self.root.mkdir()
        self.home.mkdir()
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for name in [n for n in os.environ if n.startswith("HERMES_")]:
            del os.environ[name]
        self.addCleanup(sys.path.__setitem__, slice(None), list(sys.path))
        for name in ("model_tools", "hermes_cli", "hermes_cli.config"):
            saved = sys.modules.pop(name, None)
            self.addCleanup(lambda n=name, s=saved: sys.modules.__setitem__(n, s) if s else sys.modules.pop(n, None))

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def config(self, cfg):
        self.write("model_tools.py", "")
        self.write("hermes_cli/__init__.py", "")
        self.write("hermes_cli/config.py", f"def load_config(): return {cfg!r}\n")
        return hermes.load_orchestrator_config_from_hermes(hermes.HermesCheckout.from_paths(self.root, self.home))

    def test_live_runs_have_hermes_ask_before_a_dangerous_command(self):
        ready = hermes.RoleRuntimeStatus(role="r", spec=PLANNER, ready=True)
        status = {"planner": ready, "implementer": ready, "toolsets": ["terminal"], "terminal_backend": "local",
                  "orchestrator_config": OrchestratorConfig()}
        with patch.object(hermes, "check_hermes_status", return_value=status), \
             patch.object(hermes, "HermesToolRuntime") as runtime:
            runtime.return_value.tools = ()
            hermes.build_hermes_orchestrator(None)
        self.assertEqual(os.environ.get("HERMES_INTERACTIVE"), "1")

    def test_a_caller_with_its_own_way_to_ask_keeps_it(self):
        os.environ["HERMES_GATEWAY_SESSION"] = "1"
        hermes.require_command_approval()
        self.assertNotIn("HERMES_INTERACTIVE", os.environ)

    def test_works_with_releases_that_keep_the_dispatcher_in_model_tools(self):
        self.write("model_tools.py", (
            "import json\n"
            "def get_tool_definitions(**kw):\n"
            "    return [{'function': {'name': n}} for n in ('terminal', 'todo')]\n"
            "def handle_function_call(name, args, **kw):\n"
            "    return json.dumps({'ran': name})\n"))
        runtime = hermes.HermesToolRuntime(hermes.HermesCheckout.from_paths(self.root, self.home))
        self.assertEqual(runtime.tool_names, ("terminal",))
        self.assertEqual(json.loads(runtime.execute("terminal", {}).output), {"ran": "terminal"})

    def test_a_missing_dependency_is_not_taken_for_an_old_release(self):
        self.write("model_tools.py", "import a_package_nobody_has\n")
        with self.assertRaisesRegex(ModuleNotFoundError, "a_package_nobody_has"):
            hermes.HermesToolRuntime(hermes.HermesCheckout.from_paths(self.root, self.home))

    def test_config_values(self):
        loaded = self.config({"orchestrator": {"max_review_rounds": 0, "toolsets": "file, terminal",
                                               "planner": {"reasoning_effort": "minimal"}}})
        self.assertEqual(loaded["orchestrator_config"].max_review_rounds, 0)
        self.assertEqual(loaded["toolsets"], ["file", "terminal"])
        self.assertEqual(loaded["planner_spec"].reasoning_effort, ReasoningEffort.LOW)

    def test_dry_run_does_not_trust_bytecode_from_before_its_own_fix(self):
        driver = hermes.DryRunScriptedAdapter("/tmp/x")
        spec = ModelSpec("d", "m")
        commands = [tc.arguments["command"] for _ in range(8)
                    for tc in driver._implementer_step(request(spec), 1).tool_calls if tc.name == "terminal"]
        self.assertEqual(len(commands), 2)
        for command in commands:
            self.assertIn("python3 -B ", command)

    def test_cli_explains_a_wrong_path_without_a_traceback(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(hermes_cli.main(["--hermes-root", str(self.root / "no"), "--status"]), 2)
        self.assertIn("not found", err.getvalue())

    def test_ctrl_c_during_a_turn_keeps_the_session(self):
        class Orch:
            turns = 0

            def run_turn(self, text):
                Orch.turns += 1
                raise KeyboardInterrupt

        ready = hermes.RoleRuntimeStatus(role="r", spec=PLANNER, ready=True)
        setup = hermes.HermesOrchestratorSetup(None, unittest.mock.Mock(), Orch(), ready, ready, "local")
        self.write("model_tools.py", "")
        stdin = unittest.mock.Mock(isatty=lambda: True)
        with patch.object(hermes_cli, "build_hermes_orchestrator", return_value=setup), \
             patch("builtins.input", side_effect=["a", "b", KeyboardInterrupt]), \
             patch.object(sys, "stdin", stdin), contextlib.redirect_stdout(io.StringIO()):
            code = hermes_cli.main(["--hermes-root", str(self.root), "--hermes-home", str(self.home)])
        self.assertEqual((code, Orch.turns), (0, 2))


if __name__ == "__main__":
    unittest.main()
