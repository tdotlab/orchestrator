"""Optional integrations connecting the reusable orchestrator core to external agent runtimes."""

from integrations.hermes import (
    DryRunScriptedAdapter,
    HermesCheckout,
    HermesOrchestratorSetup,
    HermesProviderRouter,
    HermesToolRuntime,
    RoleRuntimeStatus,
    build_dry_run_setup,
    build_hermes_orchestrator,
    check_hermes_status,
    load_orchestrator_config_from_hermes,
    resolve_hermes_role_runtime,
    schema_to_tool_def,
)

__all__ = [
    "DryRunScriptedAdapter",
    "HermesCheckout",
    "HermesOrchestratorSetup",
    "HermesProviderRouter",
    "HermesToolRuntime",
    "RoleRuntimeStatus",
    "build_dry_run_setup",
    "build_hermes_orchestrator",
    "check_hermes_status",
    "load_orchestrator_config_from_hermes",
    "resolve_hermes_role_runtime",
    "schema_to_tool_def",
]
