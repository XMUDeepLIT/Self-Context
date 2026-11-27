"""Stage native assets and export original BCP answers."""

from __future__ import annotations

import json
import os
import runpy
import shutil
from pathlib import Path
from typing import Any

from .. import runner
from ..config import Site
from ..experiments import Experiment
from . import metadata, native_jobs, qc_runtime, settings
from .model import RunPlan


def stage_clm_profile(experiment: Experiment, site: Site, output: Path) -> Path:
    """Prepare a run-local CLM profile using its supplied native assets."""
    # Load native staging code only for the selected benchmark.
    # pylint: disable-next=import-outside-toplevel
    from harnesses.bcp_clm import stage_tasks

    path, profile = settings.load_profile(experiment)
    backend = settings.bcp_backend()
    template = None
    if backend == "agentenv":
        templates = json.loads(
            (path.parent / profile["template_map"]).read_text()
        )
        if len(set(templates.values())) != 1:
            raise runner.RunConfigurationError(
                "BCP CLM requires one explicit generic prebuilt template"
            )
        template = next(iter(templates.values()))
    harbor = profile["assets"]["harbor"]
    return stage_tasks(
        site.data_dir / "bcp/build/tasks830.jsonl",
        output / "clm-assets",
        template=template,
        backend=backend,
        runtime_evidence=Path(os.environ["BCP_CLM_RUNTIME_EVIDENCE"])
        if os.environ.get("BCP_CLM_RUNTIME_EVIDENCE")
        else None,
        service_url=os.environ["BCP_SEARCH_URL"],
        owner=profile["owner"],
        harbor_asset=path.parent / harbor["path"],
        harbor_manifest=path.parent / harbor["manifest"],
    )


def export_bcp_clm(jobs, tasks, output: Path, model, limit: int = 0) -> Path:
    """Extract canonical BCP episodes from native CLM trial artifacts."""
    # Load native staging code only for the selected benchmark.
    # pylint: disable-next=import-outside-toplevel
    from harnesses.bcp_clm import canonical_rows, convert_episodes

    ids = sorted(str(row["task_id"]) for row in canonical_rows(tasks))
    return convert_episodes(
        jobs,
        tasks,
        output,
        model=model,
        expected_ids=ids[:limit] if limit else ids,
    )


def stage_spell(site: Site, output: Path) -> None:
    """Prepare the run-local SPELL bundle and job inputs."""
    destination = output / "spell-runtime"
    shutil.copytree(site.root / "baselines/spell/bcp", destination / "bcp")
    shutil.copytree(
        site.root / "baselines/spell/upstream/config",
        destination / "upstream/config",
    )
    (destination / "bcp/spell-bench-local").chmod(0o700)
    (destination / "bundle").mkdir()
    (destination / "bundle/spell-bundle.tar").symlink_to(
        settings.spell_bundle(site).resolve()
    )


def prepare(
    experiment: Experiment,
    site: Site,
    plan: RunPlan,
    env: dict[str, str],
    output: Path,
    manifest: dict[str, Any],
) -> None:
    """Stage the method's run-local files before process dispatch."""
    if (
        experiment.benchmark == "qwenclaw"
        and not settings.uses_installed_actor(experiment)
    ):
        qc_runtime.stage(
            Path(os.environ["QWENCLAW_OPENCLAW_HOME"]),
            output,
            os.environ["QWENCLAW_PROVIDER"],
            site.api_key,
            streaming_usage=experiment.method
            in qc_runtime.BUFFERED_GATEWAY_METHODS,
        )
        if settings.native_backend(experiment) == "docker":
            manifest["native_evidence"] = {
                "backend": "docker",
                "actor": "original QC OpenClaw",
                "docker_image": os.environ["QWENCLAW_DOCKER_IMAGE"],
                "docker_network": os.environ.get(
                    "QWENCLAW_DOCKER_NETWORK", "default"
                ),
                "image_matches_exported_base": True,
                "native_verifier": True,
            }
    if experiment.benchmark == "bcp":
        runner.stage_bcp_layout(site, output)
    if experiment.method == "spell" and experiment.benchmark == "bcp":
        stage_spell(site, output)
    if experiment.method == "acm" and settings.uses_installed_actor(experiment):
        settings.native_imports(site)

        stage_payload = runpy.run_path(
            str(site.root / "baselines/acm/resources.py")
        )["stage_payload"]
        env["NATIVE_POLICY_PAYLOAD"] = str(
            stage_payload(output / "acm-payload")
        )
    if settings.uses_installed_actor(experiment):
        staged = (
            stage_clm_profile(experiment, site, output)
            if experiment.benchmark == "bcp"
            else None
        )
        built = native_jobs.build(experiment, site, plan, env, staged)
        env.update(built["environment"])
        config_path = output / "native-config.json"
        with open(
            config_path,
            "x",
            opener=lambda name, flags: os.open(name, flags, 0o600),
            encoding="utf-8",
        ) as handle:
            json.dump(built["job"], handle, indent=2)
        manifest["native_job"] = metadata.redact(built["job"])
        manifest["artifact_contract"] = built["artifact_contract"]
        if built.get("evidence"):
            manifest["native_evidence"] = metadata.redact(built["evidence"])
