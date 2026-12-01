"""Resolve method identities and native resource profiles."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from .. import runner
from ..config import Site
from ..experiments import BENCHMARKS, Experiment

PROXY_METHODS = {
    "self-context",
    "vanilla",
    "sla",
    "graph-only",
    "fold-only",
    "flat-xml",
}
INSTALLED_METHODS = {"acm", "spell", "clm"}
FOLDERS = {"context-folding": "folding", "self-compacting": "selfcompact"}
AGENTS = {
    "acm": "harnesses.native.acm:AcmSmokeAgent",
    "spell": "harnesses.native.spell_agent:SpellTBAgent",
    "clm": "clm_harness.clm_agent.harness:ClmAgent",
}


def spell_bundle(site: Site) -> Path:
    """Resolve the prepared SPELL bundle path without opening it."""
    return Path(
        os.environ.get(
            "SPELL_BUNDLE",
            site.baselines_dir / "spell/bundle/spell-bundle.tar",
        )
    )


def native_imports(site: Site) -> None:
    """Make the release's first-party harness package importable."""
    if str(site.benchmarks_dir) not in sys.path:
        sys.path.insert(0, str(site.benchmarks_dir))


def uses_installed_actor(experiment: Experiment) -> bool:
    """Check whether the benchmark uses a native installed actor."""
    return (
        experiment.benchmark == "tb21"
        or (
            experiment.method in INSTALLED_METHODS
            and experiment.benchmark == "qwenclaw"
        )
        or (experiment.method == "clm" and experiment.benchmark == "bcp")
    )


def profile_key(experiment: Experiment) -> str:
    """Select the benchmark's external resource-profile variable."""
    if experiment.benchmark == "bcp":
        return (
            "BCP_CLM_PROFILE"
            if os.environ.get("BCP_CLM_PROFILE")
            else "BCP_NATIVE_PROFILE"
        )
    if experiment.method == "clm":
        return (
            "TB21_CLM_PROFILE"
            if experiment.benchmark == "tb21"
            else "QWENCLAW_CLM_PROFILE"
        )
    return (
        "TB21_PROFILE" if experiment.benchmark == "tb21" else "QWENCLAW_PROFILE"
    )


def python_key(experiment: Experiment) -> str:
    """Select the isolated interpreter required by the native actor."""
    if experiment.method == "clm":
        return "CLM_PYTHON"
    return (
        "NATIVE_PYTHON"
        if uses_installed_actor(experiment)
        else "QWENCLAW_PYTHON"
    )


def load_profile(experiment: Experiment) -> tuple[Path, dict[str, Any]]:
    """Read the explicit external resource profile for this experiment."""
    path = Path(os.environ[profile_key(experiment)]).resolve()
    return (path, json.loads(path.read_text(encoding="utf-8")))


def canonical_ids(
    experiment: Experiment, site: Site, limit: int = 0
) -> list[str]:
    """Load and validate canonical benchmark task identities."""
    if experiment.benchmark == "bcp":
        rows = [
            json.loads(line)
            for line in (
                (site.data_dir / "bcp/build/tasks830.jsonl")
                .read_text()
                .splitlines()
            )
            if line.strip()
        ]
        ids = [str(row.get("task_id", row.get("id"))) for row in rows]
        if experiment.method == "clm":
            ids.sort()
    else:
        path, data = load_profile(experiment)
        ids = sorted(
            child.name
            for child in (path.parent / data["tasks"]).iterdir()
            if child.is_dir()
        )
    expected = BENCHMARKS[experiment.benchmark].tasks
    if len(ids) != expected or len(set(ids)) != expected or "None" in ids:
        raise runner.RunConfigurationError(
            f"Expected {expected} distinct canonical task IDs"
        )
    return ids[:limit] if limit else ids


def method_folder(method) -> str:
    """Resolve a public method name to its packaged baseline directory."""
    return FOLDERS.get(method, method)


def environment_path(key) -> str:
    """Show an explicit resource path or its unresolved variable name."""
    return os.environ.get(key) or f"${{{key}}}"


def bcp_backend() -> str:
    """Resolve the selected native profile's explicit backend."""
    profile_backend = None
    path = os.environ.get("BCP_CLM_PROFILE") or os.environ.get(
        "BCP_NATIVE_PROFILE"
    )
    if path and Path(path).is_file():
        profile_backend = json.loads(
            Path(path).read_text(encoding="utf-8")
        ).get("backend")
    selected = os.environ.get("BCP_CLM_BACKEND") or profile_backend or "docker"
    if selected not in {"docker", "agentenv"}:
        raise runner.RunConfigurationError(
            "BCP_CLM_BACKEND must be docker or agentenv"
        )
    if profile_backend is not None and selected != profile_backend:
        raise runner.RunConfigurationError(
            "Backend differs from staged BCP profile; restage explicitly"
        )
    return selected


def native_method_config(site: Site) -> Path:
    """The original mini-swe recipe is shipped; an override is optional."""
    return Path(
        os.environ.get("NATIVE_METHOD_CONFIG")
        or site.configs_dir / "native/mini_swe.yaml"
    )


def qc_actor_paths(output: Path) -> tuple[Path, Path]:
    """Return run-local OpenClaw home and runtime-environment paths."""
    return output / "qc-actor/home", output / "qc-actor/runtime.env"


def native_backend(experiment: Experiment) -> str:
    """Explicit host-Docker fallback; AgentENV remains the default."""
    selected = os.environ.get("NATIVE_BACKEND", "agentenv")
    if selected not in {"agentenv", "docker"}:
        raise runner.RunConfigurationError(
            "NATIVE_BACKEND must be agentenv or docker"
        )
    if selected == "docker" and (
        experiment.benchmark not in {"tb21", "qwenclaw"}
        or experiment.method != "self-context"
    ):
        raise runner.RunConfigurationError(
            "NATIVE_BACKEND=docker currently supports only TB/QC Self-Context"
        )
    return selected
