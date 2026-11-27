"""Validate resources and interfaces before output reservation."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .. import runner
from ..config import Site
from ..experiments import Experiment
from ..network import validate_sandbox_url
from . import (
    bcp_runtime,
    environment,
    interfaces,
    native_jobs,
    qc_runtime,
    security,
    settings,
)
from .model import RunPlan


def check(plan: RunPlan, experiment: Experiment, site: Site) -> None:
    """Validate local prerequisites before reserving run output."""
    missing = [
        item["path"] for item in plan["resources"] if not item["available"]
    ]
    missing += [
        item["name"]
        for item in plan["required_environment"]
        if not item["available"]
    ]
    missing += [
        "Python module " + item["module"]
        for item in plan["python_requirements"]
        if not item["available"]
    ]
    if missing:
        raise runner.RunConfigurationError(
            "Missing required local resources/environment:\n  "
            + "\n  ".join(missing)
        )
    if Path(plan["output"]).exists():
        raise FileExistsError("Output already exists: " + plan["output"])
    security.validate_url(site.model_base_url, "MODEL_BASE_URL")
    security.validate_url(
        site.judge_base_url or site.model_base_url, "JUDGE_BASE_URL"
    )
    if (
        experiment.benchmark == "tb21"
        and experiment.method not in settings.INSTALLED_METHODS
    ) and not settings.native_method_config(site).is_file():
        raise runner.RunConfigurationError("Missing native actor config")
    for key in ("BCP_SEARCH_URL", "NATIVE_POLICY_PUBLIC_URL"):
        if os.environ.get(key):
            security.validate_url(os.environ[key], key)
    if (
        experiment.benchmark == "bcp"
        and experiment.method == "clm"
        and (settings.bcp_backend() == "agentenv")
    ):
        validate_sandbox_url(os.environ["BCP_SEARCH_URL"])
    settings.canonical_ids(experiment, site, plan["task_limit"])
    env = environment.for_run(
        experiment,
        site,
        Path(plan["output"]),
        plan["proxy_port"],
        plan["gate_port"],
        plan.get("judge_port"),
    )
    if experiment.benchmark != "bcp" or experiment.method == "clm":
        settings.native_imports(site)
        # Native resources must be on sys.path before importing adapters.
        # pylint: disable-next=import-outside-toplevel
        from harnesses.native.assets import (
            validate_connection,
            validate_profile,
        )

        host_docker = (
            experiment.benchmark == "bcp" and settings.bcp_backend() == "docker"
        ) or (
            experiment.benchmark != "bcp"
            and settings.native_backend(experiment) == "docker"
        )
        if host_docker:
            bcp_runtime.check_docker_tools()
        else:
            validate_connection(env)
        profile_path, _ = settings.load_profile(experiment)
        profile = validate_profile(profile_path)
        benchmark = {
            "tb21": "terminal-bench",
            "qwenclaw": "qwenclawbench",
            "bcp": "bcp-clm",
        }[experiment.benchmark]
        if profile["benchmark"] != benchmark or (
            not host_docker and profile["owner"] != env["AGENTENV_OWNER"]
        ):
            raise runner.RunConfigurationError(
                "Profile benchmark/owner does not match experiment"
            )
        if experiment.benchmark == "bcp":
            if not host_docker:
                templates = json.loads(
                    (profile_path.parent / profile["template_map"]).read_text()
                )
                if len(set(templates.values())) != 1:
                    raise runner.RunConfigurationError(
                        "BCP CLM requires one verified generic template"
                    )
            canonical_hash = hashlib.sha256(
                (site.data_dir / "bcp/build/tasks830.jsonl").read_bytes()
            ).hexdigest()
            if profile.get("host_tasks_sha256") != canonical_hash:
                raise runner.RunConfigurationError(
                    "BCP CLM profile must match the canonical host task export"
                )
        if (
            experiment.method == "clm"
            and profile.get("harbor_version") != "0.16.1"
        ):
            raise runner.RunConfigurationError(
                "CLM requires its Harbor 0.16.1 profile"
            )
        built = (
            native_jobs.build(experiment, site, plan, env)
            if settings.uses_installed_actor(experiment)
            else None
        )
        interfaces.check_native(experiment, site, env, built)
    if (
        experiment.benchmark != "bcp"
        and experiment.method
        not in settings.PROXY_METHODS | settings.INSTALLED_METHODS
    ):
        policy = next(
            row["argv"] for row in plan["commands"] if row["role"] == "policy"
        )
        interfaces.check_policy(Path(policy[policy.index("--source") + 1]), env)
    if experiment.method == "spell" and settings.uses_installed_actor(
        experiment
    ):
        # Native resources must be on sys.path before importing adapters.
        # pylint: disable-next=import-outside-toplevel
        from baselines.spell.resources import validate_resources

        validate_resources(env, settings.spell_bundle(site))
    if experiment.benchmark == "qwenclaw" and (
        not settings.uses_installed_actor(experiment)
    ):
        config = json.loads(
            (
                Path(os.environ["QWENCLAW_OPENCLAW_HOME"]) / "openclaw.json"
            ).read_text()
        )
        qc_runtime.config_for_actor(
            Path(os.environ["QWENCLAW_OPENCLAW_HOME"]),
            os.environ["QWENCLAW_PROVIDER"],
            site.api_key,
            streaming_usage=experiment.method
            in qc_runtime.BUFFERED_GATEWAY_METHODS,
        )
        provider = config["models"]["providers"].get(
            os.environ["QWENCLAW_PROVIDER"]
        )
        if not provider or not provider.get("models"):
            raise runner.RunConfigurationError(
                "OpenClaw requires the explicit provider and model entry"
            )
        if settings.native_backend(experiment) == "docker":
            # Native resource paths must precede harness imports.
            # pylint: disable-next=import-outside-toplevel
            from harnesses.qwenclawbench.docker_transport import (
                validate_profile_image,
            )

            validate_profile_image(
                profile_path, profile, os.environ["QWENCLAW_DOCKER_IMAGE"]
            )
        templates = json.loads(
            (profile_path.parent / profile["template_map"]).read_text()
        )
        if (
            settings.native_backend(experiment) == "agentenv"
            and len(set(templates.values())) != 1
        ):
            raise runner.RunConfigurationError(
                "OpenClaw QC requires one shared verified template"
            )
    if (
        experiment.method == "context-folding"
        and experiment.benchmark == "bcp"
        and not 1
        <= int(env["FOLD_TOOL_WORKERS"])
        <= int(env["FOLD_CPU_REQUEST"])
    ):
        raise runner.RunConfigurationError(
            "Require 1 <= FOLD_TOOL_WORKERS <= FOLD_CPU_REQUEST"
        )
