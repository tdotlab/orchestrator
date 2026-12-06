import os
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from integrations.hermes import HermesCheckout


class PortabilityTests(unittest.TestCase):
    def test_distribution_includes_bridge_and_console_command(self):
        data = tomllib.loads((Path(__file__).parents[1] / 'pyproject.toml').read_text())
        self.assertIn('integrations*', data['tool']['setuptools']['packages']['find']['include'])
        self.assertEqual(data['project']['scripts']['hermes-orchestrator'], 'integrations.hermes_cli:main')

    def test_dry_run_rejects_scripted_success_when_tools_fail(self):
        from integrations.hermes import dry_run_tools_verified
        from orchestrator.types import ToolExecutionResult
        def result(name, failed=False, output=''):
            return ToolExecutionResult(call_id='', name=name, output=output, is_error=failed)
        good = [result('write_file'), result('write_file'), result('terminal', True, 'AssertionError'),
                result('patch'), result('read_file'), result('terminal', output='Ran 1 test\\nOK')]
        self.assertTrue(dry_run_tools_verified(good))
        missing_test = list(good)
        missing_test[-1] = result('terminal', output='Ran 0 tests\\nOK')
        self.assertFalse(dry_run_tools_verified(missing_test))
        good[0] = result('write_file', True)
        self.assertFalse(dry_run_tools_verified(good))
        self.assertFalse(dry_run_tools_verified([]))

    def test_dry_run_workspace_created_by_backend_and_never_reused(self):
        import json
        from integrations.hermes import create_dry_run_workspace
        class Runtime:
            def __init__(self):
                self.commands = []
            def execute(self, name, args):
                from orchestrator.types import ToolExecutionResult
                self.commands.append(args['command'])
                return ToolExecutionResult(call_id='', name=name, output=json.dumps({'exit_code': 0, 'output': '/tmp/hermes-orchestrator-abc12345\n'}), is_error=False)
        runtime = Runtime()
        self.assertEqual(create_dry_run_workspace(runtime), '/tmp/hermes-orchestrator-abc12345')
        self.assertIn('mktemp -d', runtime.commands[0])
        self.assertNotIn('rm ', runtime.commands[0])

    def test_unsupported_hermes_api_mode_not_reported_ready(self):
        from integrations.hermes import resolve_hermes_role_runtime
        from orchestrator.types import ModelSpec
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'source'
            (root / 'tools').mkdir(parents=True)
            (root / 'tools' / 'calls.py').touch()
            home = Path(tmp) / 'home'
            home.mkdir()
            checkout = HermesCheckout.from_paths(root, home)
            with patch.dict(os.environ):
                status = resolve_hermes_role_runtime(checkout, role='planner', spec=ModelSpec('x', 'y'),
                    runtime_resolver=lambda **kw: {'provider':'x', 'api_mode':'codex_app_server', 'api_key':'placeholder'})
            self.assertFalse(status.ready)
            self.assertIn('codex_app_server', status.error)

    def test_runtime_rejects_unexposed_tool_without_dispatch(self):
        from integrations.hermes import HermesToolRuntime
        with tempfile.TemporaryDirectory() as tmp:
            root, home = Path(tmp) / 'src', Path(tmp) / 'home'
            (root / 'tools').mkdir(parents=True)
            (root / 'tools' / 'calls.py').touch()
            home.mkdir()
            calls = []
            def handler(*args, **kwargs):
                calls.append(args)
                return '{}'
            with patch.dict(os.environ):
                runtime = HermesToolRuntime(HermesCheckout.from_paths(root, home),
                    schemas_fn=lambda **kw: [], handle_call_fn=handler)
                result = runtime.execute('terminal', {'command': 'true'})
            self.assertTrue(result.is_error)
            self.assertEqual(calls, [])

    def test_dry_run_rejects_missing_tools_before_workspace_allocation(self):
        from integrations.hermes import build_dry_run_setup
        from unittest.mock import Mock
        runtime = Mock()
        runtime.tool_names = ('read_file', 'write_file')
        with patch('integrations.hermes.load_orchestrator_config_from_hermes',
                   return_value={'toolsets': ['file']}), \
             patch('integrations.hermes.HermesToolRuntime', return_value=runtime), \
             patch('integrations.hermes.create_dry_run_workspace', side_effect=RuntimeError('allocation happened')) as allocate:
            with self.assertRaisesRegex(RuntimeError, 'terminal'):
                build_dry_run_setup(Mock(spec=HermesCheckout))
            allocate.assert_not_called()

    def test_allocated_workspace_is_reported_before_later_setup_failure(self):
        import contextlib
        import io
        from unittest.mock import Mock
        from integrations.hermes import build_dry_run_setup
        runtime = Mock()
        runtime.tool_names = ('terminal', 'read_file', 'write_file', 'patch')
        output = io.StringIO()
        with patch('integrations.hermes.load_orchestrator_config_from_hermes', return_value={'toolsets': ['file', 'terminal'], 'orchestrator_config': Mock()}), \
             patch('integrations.hermes.HermesToolRuntime', return_value=runtime), \
             patch('integrations.hermes.create_dry_run_workspace', return_value='/tmp/hermes-orchestrator-test'), \
             patch('integrations.hermes.Orchestrator', side_effect=RuntimeError('setup failed')), \
             contextlib.redirect_stdout(output):
            with self.assertRaisesRegex(RuntimeError, 'setup failed'):
                build_dry_run_setup(Mock(spec=HermesCheckout))
        self.assertIn('/tmp/hermes-orchestrator-test', output.getvalue())

    def test_checkout_discovers_explicit_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'source'
            (root / 'tools').mkdir(parents=True)
            (root / 'tools' / 'calls.py').touch()
            home = Path(tmp) / 'home'
            home.mkdir()
            with patch.dict(os.environ, {'HERMES_AGENT_ROOT': str(root), 'HERMES_HOME': str(home)}):
                checkout = HermesCheckout.discover()
            self.assertEqual(checkout.hermes_root, root.resolve())
            self.assertEqual(checkout.hermes_home, home.resolve())
