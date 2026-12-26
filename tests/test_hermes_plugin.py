"""Routing tests for the Hermes picker-entry plugin, with Hermes stubbed out."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PLUGIN = Path(__file__).parents[1] / "hermes-plugin" / "model-providers" / "orchestrator" / "__init__.py"
TOOLS = [{"type": "function", "function": {"name": n}} for n in ("read_file", "terminal")]


def reply(content="", tools=()):
    calls = [SimpleNamespace(function=SimpleNamespace(name=n)) for n in tools] or None
    message = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(model=None, choices=[SimpleNamespace(message=message)])


class PluginRouting(unittest.TestCase):
    def setUp(self):
        self.calls, self.replies, self.review = [], [], False
        self.profiles = []

        class ProviderProfile:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        def call_llm(**kwargs):
            self.calls.append(kwargs)
            answer = self.replies.pop(0)
            return answer() if callable(answer) else answer

        slot = lambda model: {"provider": "p", "model": model, "reasoning_effort": "low"}
        stubs = {
            "providers": types.SimpleNamespace(register_provider=self.profiles.append),
            "providers.base": types.SimpleNamespace(ProviderProfile=ProviderProfile),
            "agent": types.ModuleType("agent"),
            "agent.auxiliary_client": types.SimpleNamespace(
                call_llm=call_llm, resolve_provider_client=lambda **kw: (object(), kw["model"])),
            "hermes_cli": types.ModuleType("hermes_cli"),
            "hermes_cli.config": types.SimpleNamespace(load_config=lambda: {"orchestrator": {
                "planner": slot("big"), "implementer": slot("small"), "review": self.review}}),
            "hermes_constants": types.SimpleNamespace(parse_reasoning_effort=lambda e: {"effort": e}),
        }
        patcher = mock.patch.dict(sys.modules, stubs)
        patcher.start()
        self.addCleanup(patcher.stop)
        spec = importlib.util.spec_from_file_location("orchestrator_provider", PLUGIN)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.client = self.profiles[0].create_client()

    def send(self, *messages, tools=TOOLS):
        return self.client.chat.completions.create(messages=list(messages), tools=tools)

    def models(self):
        return [c["model"] for c in self.calls]

    def test_plan_then_implementer(self):
        self.replies = [reply("1. do it"), reply("", ["terminal"])]
        done = self.send({"role": "user", "content": "fix it"})
        self.assertEqual(self.models(), ["big", "small"])
        self.assertEqual([t["function"]["name"] for t in self.calls[0]["tools"]], ["read_file"])
        self.assertTrue(done.choices[0].message.content.startswith("**Plan"))

    def test_tool_loop_stays_with_implementer(self):
        self.replies = [reply("done")]
        self.send({"role": "user", "content": "fix it"},
                  {"role": "assistant", "content": "**Plan**\n1", "tool_calls": [{}]},
                  {"role": "tool", "content": "ok"})
        self.assertEqual(self.models(), ["small"])

    def test_planner_can_answer_directly(self):
        self.replies = [reply("ANSWER: 4")]
        done = self.send({"role": "user", "content": "2+2?"})
        self.assertEqual(done.choices[0].message.content, "4")
        self.assertEqual(self.models(), ["big"])

    def test_empty_plan_still_reaches_implementer(self):
        self.replies = [reply(""), reply("done")]
        self.send({"role": "user", "content": "fix it"})
        self.assertEqual(self.models(), ["big", "small"])

    def test_call_without_tools_is_passed_through(self):
        self.replies = [reply("A title")]
        self.send({"role": "user", "content": "name this chat"}, tools=None)
        self.assertEqual(self.models(), ["small"])

    def test_review_sends_work_back_once(self):
        self.review = True
        history = [{"role": "user", "content": "fix it"},
                   {"role": "assistant", "content": "**Plan**\n1", "tool_calls": [{}]},
                   {"role": "tool", "content": "failed"}]
        self.replies = [reply("all good"), reply("the test still fails"), reply("", ["terminal"])]
        done = self.send(*history)
        self.assertEqual(self.models(), ["small", "big", "small"])
        self.assertTrue(done.choices[0].message.content.startswith("**Review"))

    def test_fallback_onto_itself_is_refused(self):
        def fall_back():
            self.profiles[0].create_client()

        self.replies = [fall_back]
        with self.assertRaisesRegex(RuntimeError, "planner p/big failed"):
            self.send({"role": "user", "content": "fix it"})
        self.profiles[0].create_client()  # fine again once the call is over


if __name__ == "__main__":
    unittest.main()
