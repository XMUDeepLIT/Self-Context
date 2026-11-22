"""BrowseComp-Plus commands and resource planning."""

from __future__ import annotations

import sys
from pathlib import Path

from ... import runner
from ...experiments import MODELS
from ...network import Listener
from .. import bcp_runtime, commands, resources, settings
from ..model import PlanContext, RunPlan
from . import native
from .base import BenchmarkAdapter


class BrowseCompAdapter(BenchmarkAdapter):
    """Plan BrowseComp-Plus runs with the selected context policy."""

    def plan(self, context: PlanContext, plan: RunPlan) -> None:
        """Add BCP data resources and the selected method's actor command."""
        experiment = context.experiment
        site = context.site
        output = context.output
        limit = context.limit
        method = experiment.method
        gate_port = context.gate_listener.port
        for name in (
            "tasks830.jsonl",
            "bm25.pkl",
            "corpus.jsonl",
            "corpus_offsets.json",
        ):
            resources.require_file(
                plan, site.data_dir / "bcp/build" / name, "canonical BCP data"
            )
        for name in ("bm25.py", "common.py"):
            resources.require_file(
                plan,
                site.root / "vendor/bcp/src" / name,
                "canonical retrieval source",
            )
        resources.require_file(
            plan,
            site.model_dir / "Qwen3-8B",
            "retrieval tokenizer",
            "directory",
        )
        resources.require_file(
            plan,
            site.root / "src/self_context/window_gate.py",
            "BCP 131072-token admission gate",
        )
        plan["commands"].append(
            {
                "role": "gate",
                "argv": [
                    sys.executable,
                    "-m",
                    "self_context.window_gate",
                    "--upstream",
                    site.model_base_url,
                    "--tokenizer",
                    str(site.model_dir / f"{MODELS[experiment.model]}-FP8"),
                    "--window",
                    "131072",
                    "--port",
                    str(gate_port),
                    "--trace-full",
                    str(output / "gate.full.jsonl"),
                ],
            }
        )
        strategies = {name: self.react for name in settings.PROXY_METHODS}
        strategies.update(
            acm=self.acm,
            **{
                "context-folding": self.folding,
                "self-compacting": self.compacting,
                "mem1": self.compacting,
                "spell": self.spell,
                "clm": self.clm,
            },
        )
        command = strategies[method](context, plan)
        if method not in settings.PROXY_METHODS | {"acm"}:
            plan["commands"].append(
                {
                    "role": "transport",
                    "argv": commands.transport(
                        context.gate_listener.local_api_url,
                        context.listener,
                        output,
                    ),
                }
            )
        plan["commands"].append({"role": "actor", "argv": command})
        if method == "clm":
            plan["commands"].append(
                {
                    "role": "export",
                    "argv": [
                        sys.executable,
                        "-m",
                        "self_context.launch",
                        "export-bcp-clm",
                        "--jobs",
                        str(output / "native"),
                        "--tasks",
                        str(site.data_dir / "bcp/build/tasks830.jsonl"),
                        "--output",
                        str(output / "actor/episodes.jsonl"),
                        "--model",
                        MODELS[experiment.model],
                        "--limit",
                        str(limit),
                    ],
                }
            )

    def react(self, context: PlanContext, plan: RunPlan) -> list[str]:
        """Build the shared proxy-driven BCP actor command."""
        experiment = context.experiment
        site = context.site
        output = context.output
        port = context.listener.port
        limit = context.limit
        plan["commands"].append({"role": "proxy", "argv": commands.proxy(port)})
        command = runner.bcp_proxy_command(
            experiment, site, output, port, limit
        )
        plan["budgets"] = {
            "actor_turns": 30,
            "tool_calls": 30,
            "context_tokens": 131072,
            "max_output_tokens": 1024,
        }
        return command

    def acm(self, context: PlanContext, plan: RunPlan) -> list[str]:
        """Build the BCP ACM actor and archive command."""
        experiment = context.experiment
        output = context.output
        port = context.listener.port
        limit = context.limit
        base = (
            context.site.root
            / "baselines"
            / settings.method_folder(context.experiment.method)
        )
        plan["commands"].append({"role": "proxy", "argv": commands.proxy(port)})
        command = [
            sys.executable,
            str(base / "react_acm.py"),
            "--proxy",
            Listener(port).local_api_url,
            "--model",
            MODELS[experiment.model] + "+passthrough",
            "--limit",
            str(limit),
            "--tasks",
            "tasks830.jsonl",
            "--max-tokens",
            "1024",
            "--out",
            str(output / "episodes.jsonl"),
        ]
        plan["budgets"] = {
            "actor_turns": 30,
            "tool_calls": 30,
            "context_tokens": 131072,
        }
        return command

    def folding(self, context: PlanContext, plan: RunPlan) -> list[str]:
        """Build the BCP Context-Folding actor command."""
        experiment = context.experiment
        output = context.output
        limit = context.limit
        base = (
            context.site.root
            / "baselines"
            / settings.method_folder(context.experiment.method)
        )
        command = [
            sys.executable,
            str(base / "run_bcp_v8_pod.py"),
            "--model",
            MODELS[experiment.model],
            "--out",
            str(output / "actor"),
            "--seed",
            str(experiment.seed),
            "--limit",
            str(limit),
            "--workers",
            str(limit or 830),
        ]
        for key in ("FOLD_CPU_REQUEST", "FOLD_TOOL_WORKERS"):
            resources.require_environment(
                plan, key, "physical retrieval worker admission"
            )
        plan["budgets"] = {
            "model_calls": 36,
            "external_tool_calls": 30,
            "context_tokens": 131072,
            "session_seconds": 5400,
            "native_action_seconds": 120,
        }
        return command

    def compacting(self, context: PlanContext, plan: RunPlan) -> list[str]:
        """Build the BCP Self-Compacting or MEM1 actor command."""
        experiment = context.experiment
        site = context.site
        output = context.output
        limit = context.limit
        method = context.experiment.method
        base = (
            context.site.root
            / "baselines"
            / settings.method_folder(context.experiment.method)
        )
        command = [
            sys.executable,
            str(base / "run_bcp.py"),
            "--method",
            settings.method_folder(method),
            "--model",
            MODELS[experiment.model],
            "--out",
            str(output / "actor"),
            "--seed",
            str(experiment.seed),
        ]
        if limit:
            path = site.data_dir / "bcp/build/tasks830.jsonl"
            ids = (
                ",".join(settings.canonical_ids(experiment, site, limit))
                if path.is_file()
                else "${SELECTED_TASK_IDS}"
            )
            command += ["--task-ids", ids]
        plan["budgets"] = {
            "model_calls_including_policy": 100,
            "external_tool_calls": 30,
            "context_tokens": 131072,
            "max_output_tokens": 1024,
        }
        return command

    def spell(self, context: PlanContext, plan: RunPlan) -> list[str]:
        """Build the native SPELL BCP actor command."""
        experiment = context.experiment
        site = context.site
        output = context.output
        limit = context.limit
        base = (
            context.site.root
            / "baselines"
            / settings.method_folder(context.experiment.method)
        )
        gate = context.listener.local_api_url
        resources.require_environment(
            plan, "BCP_SEARCH_URL", "canonical corpus service"
        )
        resources.require_environment(
            plan, "SPELL_RUNTIME_ROOT", "unpacked offline JVM"
        )
        resources.require_file(
            plan,
            Path(settings.environment_path("SPELL_RUNTIME_ROOT"))
            / "jre/bin/java",
            "offline JVM",
        )
        script = (
            "run_spell_bcp_q36.py"
            if experiment.model == "qwen36"
            else "run_spell_bcp.py"
        )
        command = [
            sys.executable,
            str(base / "bcp" / script),
            "--tag",
            f"seed-{experiment.seed}",
            "--out",
            str(output / "actor"),
            "--tasks",
            str(site.data_dir / "bcp/build/tasks830.jsonl"),
            "--limit",
            str(limit),
            "--gate",
            gate,
            "--search-url",
            settings.environment_path("BCP_SEARCH_URL"),
            "--spell-root",
            settings.environment_path("SPELL_RUNTIME_ROOT"),
            "--depth",
            "31",
            "--passes",
            "1",
            "--trace",
            "--no-judge",
        ]
        plan["budgets"] = {
            "depth_limit": 31,
            "chained_model_calls": 30,
            "max_output_tokens": 4096,
            "context_tokens": 131072,
            "wall_seconds": 21600,
        }
        return command

    def clm(self, context: PlanContext, plan: RunPlan) -> list[str]:
        """Build the original native CLM BCP actor command."""
        experiment = context.experiment
        site = context.site
        output = context.output
        bcp_runtime.requirements(plan, site)
        command = native.harbor_command(plan, experiment, site, output)
        resources.require_file(
            plan,
            site.root / "harnesses/bcp_clm.py",
            "BCP task builder and artifact exporter",
        )
        plan["budgets"] = {
            "max_steps": 30,
            "context_tokens": 28672,
            "reserve_tokens": 2048,
            "max_output_tokens": 4096,
            "temperature": 0,
            "top_p": 0.95,
            "enable_thinking": False,
        }
        plan["staged_profile"] = str(output / "clm-assets/profile.json")
        return command
