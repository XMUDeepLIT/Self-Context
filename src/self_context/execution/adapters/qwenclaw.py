"""QwenClawBench OpenClaw and installed-actor planning."""

from __future__ import annotations

import os
from pathlib import Path

from ...experiments import MODELS
from .. import resources, settings
from ..model import PlanContext, RunPlan
from . import native
from .base import BenchmarkAdapter


class QwenClawAdapter(BenchmarkAdapter):
    """Plan QwenClawBench actors and independent judge transport."""

    def plan(self, context: PlanContext, plan: RunPlan) -> None:
        """Add QwenClawBench resources and method-specific actor commands."""
        native.require_connection(context, plan)
        resources.require_environment(
            plan, "JUDGE_API_KEY", "original QC verifier authentication"
        )
        command = (
            native.installed_command(context, plan)
            if settings.uses_installed_actor(context.experiment)
            else self.openclaw_command(context, plan)
        )
        native.add_services(context, plan)
        native.finish(context, plan, command)

    def openclaw_command(
        self, context: PlanContext, plan: RunPlan
    ) -> list[str]:
        """Build the native OpenClaw actor command for this run."""
        experiment = context.experiment
        site = context.site
        output = context.output
        limit = context.limit
        method = experiment.method
        listener = context.listener
        for key in (
            "QWENCLAW_PROFILE",
            "QWENCLAW_PYTHON",
            "QWENCLAW_OPENCLAW_HOME",
            "QWENCLAW_PROVIDER",
        ):
            resources.require_environment(
                plan, key, "original QC OpenClaw runtime"
            )
        resources.require_file(
            plan,
            settings.environment_path("QWENCLAW_PROFILE"),
            "native profile",
        )
        resources.require_file(
            plan,
            settings.environment_path("QWENCLAW_PYTHON"),
            "native interpreter",
        )
        resources.require_file(
            plan,
            Path(settings.environment_path("QWENCLAW_OPENCLAW_HOME"))
            / "openclaw.json",
            "OpenClaw model configuration",
        )
        home, runtime = settings.qc_actor_paths(output)
        command = [
            settings.environment_path("QWENCLAW_PYTHON"),
            "-m",
            "harnesses.qwenclawbench",
            "--profile",
            settings.environment_path("QWENCLAW_PROFILE"),
            "--model",
            MODELS[experiment.model],
            "--policy",
            settings.method_folder(method),
            "--run-name",
            experiment.name.replace("/", "-"),
            "--provider",
            settings.environment_path("QWENCLAW_PROVIDER"),
            "--base-url",
            listener.public_api_url,
            "--openclaw-home",
            str(home),
            "--runtime-env",
            str(runtime),
        ]
        if method in {"self-compacting", "mem1"}:
            command += [
                "--exact-context-delegate",
                "--patch-receipts",
                str(output / "patch-receipts"),
            ]
        command += [
            "--",
            "--model",
            (
                f"{settings.environment_path("QWENCLAW_PROVIDER")}"
                f"/"
                f"{MODELS[experiment.model]}"
            ),
            "--judge",
            site.judge_model,
            "--runs",
            "1",
            "--concurrency",
            str(limit or 100),
            "--output-dir",
            str(output / "native"),
            "--log-file",
            str(output / "native.log"),
            "--no-resume",
        ]
        if limit:
            path = os.environ.get("QWENCLAW_PROFILE")
            ids = (
                ",".join(settings.canonical_ids(experiment, site, limit))
                if path and Path(path).is_file()
                else "${SELECTED_TASK_IDS}"
            )
            command += ["--suite", ids]
        return command
