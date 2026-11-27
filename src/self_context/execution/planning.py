"""Assemble an offline JSON plan through the concrete benchmark adapters."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

from .. import runner
from ..config import Site
from ..engine.proxy.native_history import HISTORY_SCHEMA
from ..experiments import BENCHMARKS, MODELS, Experiment
from ..network import Listener
from . import (
    environment,
    judge_transport,
    metadata,
    networking,
    resources,
    settings,
)
from .adapters import dispatch
from .model import PlanContext, RunPlan


def plan_launch(
    experiment: Experiment,
    site: Site,
    limit: int = 0,
    port: int | None = None,
    gate_port: int | None = None,
    judge_port: int | None = None,
) -> RunPlan:
    """Plan commands and resources without probing services."""
    if not 0 <= limit <= BENCHMARKS[experiment.benchmark].tasks:
        raise ValueError(
            "Task limit must be between zero and the full benchmark size"
        )
    port = (
        int(os.environ.get("POLICY_PROXY_PORT", "8420"))
        if port is None
        else port
    )
    gate_port = (
        int(os.environ.get("BCP_GATE_PORT", "8421"))
        if gate_port is None
        else gate_port
    )
    if gate_port == port:
        if os.environ.get("BCP_GATE_PORT") and experiment.benchmark == "bcp":
            raise runner.RunConfigurationError(
                "Gate and proxy require distinct local ports"
            )
        gate_port += 1
    output = site.output_dir / experiment.name
    env = environment.for_run(
        experiment, site, output, port, gate_port, judge_port
    )
    listener = networking.listener_for(experiment, port)
    context = PlanContext(
        experiment, site, output, listener, Listener(gate_port), limit
    )
    plan: RunPlan = {
        "history_schema": HISTORY_SCHEMA,
        "budgets": {},
        "python_requirements": [],
        "environment": {},
        "ready": False,
        "listener": {
            "port": listener.port,
            "bind_host": listener.bind_host,
            "probe_base_url": listener.probe_base_url,
            "local_api_url": listener.local_api_url,
            "public_api_url": (
                listener.public_api_url if listener.advertised_host else None
            ),
        },
        "status": "planned",
        "experiment": experiment.to_dict(),
        "output": str(output),
        "task_limit": limit,
        "selected_tasks": limit or BENCHMARKS[experiment.benchmark].tasks,
        "resources": [],
        "required_environment": [],
        "commands": [],
        "proxy_port": port,
        "gate_port": gate_port,
        "full_trajectory_requested": True,
        "recording_validation": {
            "state": "not_run",
            "gateway_is_not_final_client_history": True,
            "required": (
                [
                    "native final actor histories including last tool results",
                    "native verifier grade artifacts",
                    "provider transport evidence",
                ]
                if experiment.benchmark != "bcp"
                else [
                    (
                        "per-attempt final BCP histories including last "
                        "tool results"
                    ),
                    "tool and HTTP journals",
                    "independent judge records",
                ]
            ),
            "command": [
                sys.executable,
                "-m",
                "self_context.cli",
                "check-recording",
                str(output),
                "--benchmark",
                experiment.benchmark,
                "--model",
                experiment.model,
                "--method",
                experiment.method,
                "--seed",
                str(experiment.seed),
            ],
        },
        "grading": (
            "independent Judge.grade"
            if experiment.benchmark == "bcp"
            else "native task verifier"
        ),
    }
    resources.require_file(
        plan,
        site.model_dir / f"{MODELS[experiment.model]}-FP8",
        "actor tokenizer",
        "directory",
    )
    if experiment.method in {"graph-only", "fold-only"}:
        resources.require_file(
            plan,
            site.root / "src/self_context/engine/proxy/settings.py",
            "context profile settings",
        )
    if experiment.method == "sla":
        resources.require_file(
            plan, site.root / "baselines/sla/sla_adapter.py", "SLA adapter"
        )
    dispatch.for_benchmark(experiment.benchmark).plan(context, plan)
    if experiment.benchmark == "qwenclaw":
        resources.require_environment(
            plan,
            "NATIVE_ADVERTISE_HOST",
            "run-owned judge listener reachable by native verifier",
        )
        plan["judge_port"] = int(env["NATIVE_JUDGE_PORT"])
        plan["commands"].insert(
            0, {"role": "judge", "argv": judge_transport.command(env, output)}
        )
    if experiment.method in {"self-compacting", "mem1"}:
        directory = (
            site.root / "baselines" / settings.method_folder(experiment.method)
        )
        for name in (
            "agent.py",
            "prompts.py",
            "utils.py",
            "evaluation/browsecomp.py",
        ):
            resources.require_file(
                plan,
                directory / "official/selfcompact" / name,
                "pinned SelfCompact source",
            )
        if experiment.benchmark == "bcp":
            resources.require_file(
                plan,
                directory
                / "official/mem1_public/Mem1/inference/data_pipelines.py",
                "pinned MEM1 source manifest input",
            )
    if experiment.method == "context-folding":
        for key in (
            "SELF_CONTEXT_FOLDAGENT_PATH",
            "SELF_CONTEXT_FOLDING_BOOKKEEPING_TOKENIZER",
        ):
            resources.require_environment(
                plan, key, "explicit FoldAgent source/tokenizer"
            )
            resources.require_file(
                plan,
                settings.environment_path(key),
                "FoldAgent resource",
                "directory",
            )
    if experiment.method == "spell":
        resources.require_file(
            plan, settings.spell_bundle(site), "offline Spell bundle"
        )
        if experiment.benchmark != "bcp":
            resources.require_environment(
                plan, "SELF_CONTEXT_SHIM", "offline musl shim"
            )
            resources.require_file(
                plan,
                Path(settings.environment_path("SELF_CONTEXT_SHIM"))
                / "musl_shim.sh",
                "musl shim entry point",
            )
    if experiment.method == "acm" and settings.uses_installed_actor(experiment):
        for name in (
            "policy.yaml",
            "payload/harbor_acm.py",
            "payload/harbor_hooked_agent.py",
        ):
            resources.require_file(
                plan, site.root / "baselines/acm" / name, "ACM native payload"
            )
    if experiment.method == "clm":
        resources.require_environment(
            plan, "SELF_CONTEXT_CLM_PATH", "pinned patched CLM checkout"
        )
        resources.require_file(
            plan,
            Path(settings.environment_path("SELF_CONTEXT_CLM_PATH"))
            / "clm/clm_harness/clm_agent/harness.py",
            "CLM actor class",
        )
    modules = {"httpx", "openai", "fastapi", "uvicorn", "yaml"}
    if experiment.benchmark == "bcp" or experiment.method in {
        "context-folding",
        "self-compacting",
        "mem1",
    }:
        modules.add("transformers")
    if experiment.benchmark == "bcp":
        modules.add("numpy")
    if experiment.method == "context-folding":
        modules.update({"torch", "omegaconf", "verl"})
    plan["python_requirements"] = [
        {
            "module": name,
            "interpreter": sys.executable,
            "available": importlib.util.find_spec(name) is not None,
        }
        for name in sorted(modules)
    ]
    plan["environment"] = metadata.public_environment(env, site)
    plan["ready"] = all(
        row["available"]
        for key in (
            "resources",
            "required_environment",
            "python_requirements",
        )
        for row in plan[key]
    )
    return metadata.redact(plan)
