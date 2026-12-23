"""CLI entry point to inspect, dry-run, and run ``Orchestrator`` on an isolated Hermes checkout."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from integrations.hermes import (
    HermesCheckout,
    RoleRuntimeStatus,
    build_dry_run_setup,
    build_hermes_orchestrator,
    check_hermes_status,
    dry_run_tools_verified,
)
from orchestrator.trace import format_event, format_turn_trace
from orchestrator.types import OrchestrationStatus, OrchestratorEvent


def _format_role_status(st: RoleRuntimeStatus) -> list[str]:
    state = "READY" if st.ready else "NEEDS_LOGIN"
    lines = [
        f"  {st.role.title():<11}: [{state}] {st.spec.provider}/{st.spec.model} (effort={st.spec.reasoning_effort.value})",
        f"               api_mode={st.api_mode or '-'} base_url={st.base_url or '-'} source={st.source or '-'}",
    ]
    if st.error:
        lines.append(f"               detail={st.error}")
    if st.login_hint and not st.ready:
        lines.append(f"               hint={st.login_hint}")
    return lines


def _print_status_report(status: dict) -> None:
    print("=== Hermes Orchestrator Wiring Status ===")
    print(f"  hermes_root     : {status['hermes_root']}")
    print(f"  hermes_home     : {status['hermes_home']}")
    print(f"  terminal_backend: {status['terminal_backend']}")
    print(f"  toolsets        : {', '.join(status['toolsets'])}")
    print(f"  loaded_tools    : {', '.join(status['tools'])}")
    print("Providers:")
    for line in _format_role_status(status["planner"]):
        print(line)
    for line in _format_role_status(status["implementer"]):
        print(line)


def _run_dry_run(checkout: HermesCheckout, toolsets: list[str] | None, keep_artifacts: bool) -> int:
    print("=== Hermes + Orchestrator Real-Tool Dry Run (Scripted Models, Real Hermes Sandbox) ===")
    setup = build_dry_run_setup(
        checkout,
        toolsets=toolsets,
        on_event=lambda ev: print(f"  {format_event(ev)}"),
    )
    try:
        workdir = setup.workdir
        print(f"Loaded tools ({len(setup.tool_runtime.tools)}): {', '.join(t.name for t in setup.tool_runtime.tools)}")
        print(f"Terminal backend: {setup.terminal_backend}")
        print("--- Running orchestrated turn ---")
        result = setup.orchestrator.run_turn(
            f"Create {workdir}/calc.py and {workdir}/test_calc.py, test them inside the Hermes sandbox, and fix any bug."
        )
        print("\n--- Final Summary ---")
        print(format_turn_trace(result))
        if not dry_run_tools_verified(setup.tool_runtime.results):
            print("ERROR: dry-run tool sequence failed verification", file=sys.stderr)
            return 1
        if result.status is not OrchestrationStatus.SUCCEEDED:
            return 1
        if "Passed" not in result.response and "Verified" not in result.response:
            return 1
        return 0
    finally:
        setup.close()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m integrations.hermes_cli",
        description="Run HermesOrchestrator wired into an isolated Hermes Agent checkout.",
    )
    parser.add_argument("--hermes-root", help="Hermes checkout (or HERMES_AGENT_ROOT).")
    parser.add_argument("--hermes-home", help="Hermes data home (or HERMES_HOME).")
    parser.add_argument("--allow-default-home", action="store_true", help="Explicitly allow ~/.hermes.")
    parser.add_argument("--status", action="store_true", help="Inspect tools, sandbox, and provider auth status.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a full Planner->Implementer->Review cycle using REAL Hermes tools/Docker and scripted models.",
    )
    parser.add_argument("--keep-artifacts", action="store_true", help="Deprecated: dry-run artifacts are always retained.")
    parser.add_argument("--toolsets", default=None, help="Comma-separated Hermes toolsets (default from config.yaml).")
    parser.add_argument("--planner-provider", default=None)
    parser.add_argument("--planner-model", default=None)
    parser.add_argument("--planner-effort", default=None, choices=["none", "low", "medium", "high", "max"])
    parser.add_argument("--implementer-provider", default=None)
    parser.add_argument("--implementer-model", default=None)
    parser.add_argument("--implementer-effort", default=None, choices=["none", "low", "medium", "high", "max"])
    parser.add_argument("--review-policy", default=None, choices=["on_escalation", "smart", "always"])
    parser.add_argument("prompt", nargs="*", help="Task prompt to run with live providers.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        checkout = HermesCheckout.discover(
            args.hermes_root,
            args.hermes_home,
            allow_default_home=args.allow_default_home,
        )
    except (FileNotFoundError, ValueError) as exc:
        hint = " Pass --allow-default-home to use it." if "allow_default_home" in str(exc) else ""
        print(f"ERROR: {exc}{hint}", file=sys.stderr)
        return 2
    toolsets = [t.strip() for t in args.toolsets.split(",") if t.strip()] if args.toolsets else None

    if args.status:
        status = check_hermes_status(
            checkout,
            planner_provider=args.planner_provider,
            planner_model=args.planner_model,
            planner_effort=args.planner_effort,
            implementer_provider=args.implementer_provider,
            implementer_model=args.implementer_model,
            implementer_effort=args.implementer_effort,
            toolsets=toolsets,
        )
        _print_status_report(status)
        return 0

    if args.dry_run:
        return _run_dry_run(checkout, toolsets=toolsets, keep_artifacts=args.keep_artifacts)

    prompt_text = " ".join(args.prompt).strip()
    if not prompt_text and not sys.stdin.isatty():
        prompt_text = sys.stdin.read().strip()

    try:
        setup = build_hermes_orchestrator(
            checkout,
            planner_provider=args.planner_provider,
            planner_model=args.planner_model,
            planner_effort=args.planner_effort,
            implementer_provider=args.implementer_provider,
            implementer_model=args.implementer_model,
            implementer_effort=args.implementer_effort,
            review_policy=args.review_policy,
            toolsets=toolsets,
            require_ready=True,
            on_event=lambda ev: print(f"  {format_event(ev)}"),
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        status = check_hermes_status(
            checkout,
            planner_provider=args.planner_provider,
            planner_model=args.planner_model,
            planner_effort=args.planner_effort,
            implementer_provider=args.implementer_provider,
            implementer_model=args.implementer_model,
            implementer_effort=args.implementer_effort,
            toolsets=toolsets,
        )
        _print_status_report(status)
        return 2

    try:
        if prompt_text:
            result = setup.orchestrator.run_turn(prompt_text)
            print("\n" + format_turn_trace(result))
            print(f"\n{result.response}")
            return 0 if result.status in {OrchestrationStatus.SUCCEEDED, OrchestrationStatus.NEEDS_USER_INPUT} else 1

        print("Interactive HermesOrchestrator session (type 'exit' or Ctrl+C to quit).")
        print(
            f"Planner: {setup.planner_status.spec.provider}/{setup.planner_status.spec.model} "
            f"(effort={setup.planner_status.spec.reasoning_effort.value}) | "
            f"Implementer: {setup.implementer_status.spec.provider}/{setup.implementer_status.spec.model} "
            f"(effort={setup.implementer_status.spec.reasoning_effort.value})"
        )
        while True:
            try:
                user_line = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_line:
                continue
            if user_line.lower() in {"exit", "quit", "/exit", "/quit"}:
                break
            try:
                result = setup.orchestrator.run_turn(user_line)
            except KeyboardInterrupt:
                print("\nInterrupted. Work already done stays; type 'exit' to quit.")
                continue
            print("\n" + format_turn_trace(result))
            print(f"\n{result.response}")
        return 0
    finally:
        setup.close()


if __name__ == "__main__":
    raise SystemExit(main())
