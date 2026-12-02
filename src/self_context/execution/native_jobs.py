"""Build Harbor jobs with method-specific actors and task settings."""

from __future__ import annotations

import os
from pathlib import Path

from .. import runner
from ..config import Site
from ..experiments import MODELS, Experiment
from ..network import Listener
from . import interfaces, networking, security, settings
from .model import NativeJob, RunPlan


def build(
    experiment: Experiment,
    site: Site,
    plan: RunPlan,
    env: dict[str, str],
    staged_profile=None,
) -> NativeJob:
    """Build a native job with the original limits and budgets."""
    settings.native_imports(site)
    profile_path, profile = settings.load_profile(experiment)
    profile_path = Path(staged_profile or profile_path)
    output = Path(plan["output"])
    if experiment.benchmark == "bcp":
        # Import native harnesses after installing their resource paths.
        # pylint: disable-next=import-outside-toplevel
        from harnesses.bcp_clm import build_job

        built = build_job(
            profile_path,
            model=MODELS[experiment.model],
            job_name="run",
            jobs_dir=output / "native",
            harbor_python=Path(os.environ["CLM_PYTHON"]),
            actor_base_url=Listener(plan["proxy_port"]).local_api_url,
            clm_source=Path(os.environ["SELF_CONTEXT_CLM_PATH"]),
            concurrency=plan["selected_tasks"],
            backend=settings.bcp_backend(),
            limit=plan["task_limit"] or None,
        )
    elif experiment.method in settings.INSTALLED_METHODS:
        # Import native harnesses after installing their resource paths.
        # pylint: disable-next=import-outside-toplevel
        from harnesses.native.launch import build_installed_job

        built = build_installed_job(
            profile_path,
            policy=experiment.method,
            model=MODELS[experiment.model],
            job_name="run",
            jobs_dir=output / "native",
            harbor_python=Path(os.environ[settings.python_key(experiment)]),
            actor_base_url=site.model_base_url
            if experiment.method == "clm"
            else networking.listener_for(
                experiment, plan["proxy_port"]
            ).public_api_url,
            method_config=site.baselines_dir / "acm/policy.yaml",
            policy_payload=Path(env["NATIVE_POLICY_PAYLOAD"])
            if Path(env["NATIVE_POLICY_PAYLOAD"]).is_dir()
            else site.baselines_dir / "acm/payload",
            spell_bundle=settings.spell_bundle(site),
            shim=Path(os.environ["SELF_CONTEXT_SHIM"])
            if os.environ.get("SELF_CONTEXT_SHIM")
            else None,
            clm_source=Path(os.environ["SELF_CONTEXT_CLM_PATH"])
            if os.environ.get("SELF_CONTEXT_CLM_PATH")
            else None,
        )
    else:
        # Import native harnesses after installing their resource paths.
        # pylint: disable-next=import-outside-toplevel
        from harnesses.native.launch import load_mini_swe_config

        base = profile_path.parent
        assets = profile["assets"]
        generic = load_mini_swe_config(settings.native_method_config(site))
        if generic["agent"].get("agent_class", "default") not in {
            "default",
            "minisweagent.agents.default.DefaultAgent",
        } or generic["model"].get("model_class", "litellm") not in {
            "litellm",
            "minisweagent.models.litellm_model.LitellmModel",
        }:
            raise runner.RunConfigurationError(
                "NATIVE_METHOD_CONFIG must select the generic mini-swe "
                "actor and model"
            )
        built = {
            "job": {
                "job_name": "run",
                "jobs_dir": str(output / "native"),
                "n_attempts": 1,
                "n_concurrent_trials": plan["selected_tasks"],
                "retry": {"max_retries": 0},
                "datasets": [
                    {"path": str((base / profile["tasks"]).resolve())}
                ],
                "environment": {
                    "import_path": (
                        "harnesses.native.agentenv:AgentEnvEnvironment"
                    ),
                    "force_build": False,
                    "delete": True,
                },
                "agents": [
                    {
                        "import_path": (
                            "harnesses.native.offline_agent:MiniSweAgentOffline"
                        ),
                        "model_name": "openai/" + MODELS[experiment.model],
                        "kwargs": {"config": generic},
                    }
                ],
            },
            "environment": {
                "AGENTENV_TEMPLATE_MAP": str(
                    (base / profile["template_map"]).resolve()
                ),
                "NATIVE_MINISWE_SOURCE": str(
                    (base / assets["mini_swe"]["path"]).resolve()
                ),
                "HARBOR_AGENT_OFFLINE_BUNDLE": str(
                    (base / assets["offline_bundle"]["path"]).resolve()
                ),
                "PYTHONPATH": os.pathsep.join(
                    [
                        str(site.benchmarks_dir),
                        str(site.root / "src"),
                        str(
                            (base / assets["harbor"]["path"] / "src").resolve()
                        ),
                    ]
                ),
            },
            "argv_prefix": [
                os.environ["NATIVE_PYTHON"],
                "-m",
                "harbor.cli.main",
                "run",
            ],
            "artifact_contract": [
                "agent/mini-swe-agent.trajectory.json",
                "agent/trajectory.json",
                "verifier/reward.txt",
                "result.json",
            ],
        }
    if (
        experiment.benchmark != "bcp"
        and settings.native_backend(experiment) == "docker"
    ):
        built["job"]["environment"] = {
            "import_path": "harnesses.native.docker:NativeDockerEnvironment",
            "force_build": False,
            "delete": True,
        }
        built["environment"].pop("AGENTENV_TEMPLATE_MAP", None)
        built.setdefault("evidence", {}).update(
            backend="docker",
            native_verifier=True,
            environment="harnesses.native.docker:NativeDockerEnvironment",
        )
    if experiment.benchmark != "bcp" and experiment.method != "clm":
        key = security.actor_key(site.api_key)
        built["environment"].update(OPENAI_API_KEY=key, MSWEA_API_KEY=key)
    job = built["job"]
    job["n_attempts"] = 1
    job["retry"] = {"max_retries": 0}
    job["n_concurrent_trials"] = plan["selected_tasks"]
    if profile.get("harbor_version") == "0.16.1":
        job["orchestrator"] = {
            "type": "local",
            "n_concurrent_trials": plan["selected_tasks"],
            "retry": {"max_retries": 0},
        }
    for actor in job["agents"]:
        actor.pop("override_timeout_sec", None)
    if plan["task_limit"]:
        job["datasets"][0]["n_tasks"] = plan["task_limit"]
        job["datasets"][0]["task_names"] = settings.canonical_ids(
            experiment, site, plan["task_limit"]
        )
    if experiment.benchmark == "qwenclaw":
        job["verifier"] = {
            "env": (
                {
                    key: env[key]
                    for key in (
                        "JUDGE_BASE_URL",
                        "JUDGE_API_KEY",
                        "JUDGE_MODEL",
                    )
                }
                | {
                    "JUDGE_BASE_URL": env["NATIVE_JUDGE_BASE_URL"],
                    "JUDGE_API_KEY": "${JUDGE_API_KEY}",
                }
            )
        }
    built["environment"]["PYTHONPATH"] = os.pathsep.join(
        [
            str(site.root / "src"),
            built["environment"].get("PYTHONPATH", ""),
            env["PYTHONPATH"],
        ]
    )
    for actor in job["agents"]:
        interfaces.validate_import_path(actor["import_path"])
    custom_environment = job["environment"].get("import_path")
    if custom_environment:
        interfaces.validate_import_path(custom_environment)
    elif not (
        experiment.benchmark == "bcp"
        and experiment.method == "clm"
        and (settings.bcp_backend() == "docker")
        and (job["environment"].get("type") == "docker")
    ):
        raise runner.RunConfigurationError(
            "Unexpected unregistered native environment; TB/QC Docker uses "
            "the explicit NativeDockerEnvironment adapter"
        )
    return built
