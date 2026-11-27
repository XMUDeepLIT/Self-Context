"""Shared native actor commands and connection requirements."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from ...config import Site
from ...experiments import Experiment
from .. import bcp_runtime, commands, resources, settings
from ..model import PlanContext, RunPlan


def harbor_command(
    plan: RunPlan,
    experiment: Experiment,
    # The adapter interface passes Site to every method implementation.
    # pylint: disable-next=unused-argument
    site: Site,
    output: Path,
):
    """Build the native Harbor command for the selected interpreter."""
    key = settings.python_key(experiment)
    resources.require_environment(plan, key, "pinned native interpreter")
    resources.require_file(
        plan, settings.environment_path(key), "native interpreter"
    )
    profile_key = settings.profile_key(experiment)
    resources.require_environment(
        plan, profile_key, "vetted assets, templates and task export"
    )
    resources.require_file(
        plan, settings.environment_path(profile_key), "native profile"
    )
    return [
        settings.environment_path(key),
        "-m",
        "harbor.cli.main",
        "run",
        "--config",
        str(output / "native-config.json"),
    ]


def require_connection(context: PlanContext, plan: RunPlan) -> None:
    """Add the selected backend's connection and ownership requirements."""
    experiment = context.experiment
    method = experiment.method
    backend = settings.native_backend(experiment)
    plan["backend"] = backend
    if backend == "docker":
        resources.require_file(
            plan, shutil.which("docker") or "${DOCKER_CLI}", "host Docker CLI"
        )
        resources.require_file(
            plan, bcp_runtime.docker_socket(), "local Docker socket", "socket"
        )
        resources.require_file(
            plan,
            context.site.root / "harnesses/native/docker.py",
            "native Docker isolation adapter",
        )
        resources.require_file(
            plan,
            context.site.root / "harnesses/native/docker_isolation.py",
            "CPU-only Docker runtime inspection",
        )
        if experiment.benchmark == "qwenclaw":
            resources.require_file(
                plan,
                context.site.root
                / "harnesses/qwenclawbench/docker_transport.py",
                "native QC Docker transport",
            )
            resources.require_environment(
                plan, "QWENCLAW_DOCKER_IMAGE", "verified OpenClaw image digest"
            )
    if method != "clm":
        resources.require_environment(
            plan,
            "NATIVE_ADVERTISE_HOST",
            "host reachable by native task containers/sandboxes",
        )
    if backend == "docker":
        return
    for key in (
        "E2B_API_URL",
        "E2B_SANDBOX_URL",
        "E2B_API_KEY",
        "AGENTENV_OWNER",
    ):
        resources.require_environment(
            plan, key, "explicit AgentENV connection and ownership"
        )


def installed_command(context: PlanContext, plan: RunPlan) -> list[str]:
    """Build a command for the benchmark's installed native actor."""
    experiment = context.experiment
    site = context.site
    output = context.output
    method = experiment.method
    command = harbor_command(plan, experiment, site, output)
    resources.require_file(
        plan,
        site.root / "harnesses/native/launch.py",
        "installed native actor job builder",
    )
    if method not in settings.INSTALLED_METHODS:
        resources.require_file(
            plan,
            settings.native_method_config(site),
            "native actor prompts and sampling",
        )
    return command


def add_services(context: PlanContext, plan: RunPlan) -> None:
    """Add run-owned actor transports and policy services to the plan."""
    experiment = context.experiment
    site = context.site
    output = context.output
    port = context.listener.port
    method = experiment.method
    listener = context.listener
    if method not in settings.INSTALLED_METHODS:
        if method in settings.PROXY_METHODS:
            plan["commands"].append(
                {
                    "role": "proxy",
                    "argv": commands.proxy(port, listener.bind_host),
                }
            )
        else:
            name = (
                "native_bridge_tb.py"
                if method == "context-folding"
                and experiment.benchmark == "tb21"
                else "native_bridge_qc.py"
                if method == "context-folding"
                else "native_bridge.py"
            )
            source = (
                site.root / "baselines" / settings.method_folder(method) / name
            )
            resources.require_file(plan, source, "native context policy")
            plan["commands"].append(
                {
                    "role": "policy",
                    "argv": [
                        sys.executable,
                        "-m",
                        "self_context.launch",
                        "policy-server",
                        "--host",
                        listener.bind_host,
                        "--source",
                        str(source),
                        "--benchmark",
                        experiment.benchmark,
                        "--method",
                        settings.method_folder(method),
                        "--output",
                        str(output / "policy"),
                        "--port",
                        str(port),
                    ],
                }
            )
    if method in {"acm", "spell"}:
        plan["commands"].append(
            {
                "role": "transport",
                "argv": commands.transport(
                    site.model_base_url, listener, output
                ),
            }
        )


def finish(context: PlanContext, plan: RunPlan, command: list[str]) -> None:
    """Complete native resource requirements and backend metadata."""
    experiment = context.experiment
    limit = context.limit
    plan["commands"].append({"role": "actor", "argv": command})
    plan["budgets"] = {
        "source": "native actor configuration and task.toml deadlines",
        "n_attempts": 1,
        "n_concurrent_trials": (
            limit or (89 if experiment.benchmark == "tb21" else 100)
        ),
        "server_context_tokens": 262144,
    }
