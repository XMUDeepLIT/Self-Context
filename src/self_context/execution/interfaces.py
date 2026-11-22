"""Validate import syntax and probe the selected native interpreter."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .. import runner
from ..config import Site
from ..experiments import MODELS, Experiment
from . import settings
from .model import NativeJob


def validate_import_path(import_path: str) -> None:
    """Require a dotted module path and a class attribute name."""
    module, separator, name = import_path.partition(":")
    if (
        not separator
        or not name.isidentifier()
        or not all(part.isidentifier() for part in module.split("."))
    ):
        raise runner.RunConfigurationError(
            f"Invalid actor import path: {import_path}"
        )


def check_native(
    experiment: Experiment,
    site: Site,
    env: dict[str, str],
    built: NativeJob | None = None,
) -> None:
    """Import the native actor with network connections disabled."""
    key = settings.python_key(experiment)
    imports = (
        [actor["import_path"] for actor in built["job"]["agents"]]
        if built
        else []
    )
    if built:
        custom = built["job"]["environment"].get("import_path")
        imports.append(
            custom or "harbor.environments.docker.docker:DockerEnvironment"
        )
    for import_path in imports:
        validate_import_path(import_path)
    payload = {
        "classes": imports,
        "job": built["job"] if built else {},
        "openclaw": not built and experiment.benchmark == "qwenclaw",
    }
    if not built and experiment.benchmark == "qwenclaw":
        path, profile = settings.load_profile(experiment)
        templates = json.loads(
            (path.parent / profile["template_map"]).read_text()
        )
        env = dict(
            env,
            NATIVE_MODEL=MODELS[experiment.model],
            NATIVE_PROVIDER=os.environ["QWENCLAW_PROVIDER"],
            NATIVE_POLICY=settings.method_folder(experiment.method),
            NATIVE_RUN_NAME=experiment.name.replace("/", "-"),
            NATIVE_BASE_URL=env["NATIVE_ACTOR_BASE_URL"],
            NATIVE_OPENCLAW_HOME=env["NATIVE_QC_HOME"],
            NATIVE_OPENCLAW_ENV_FILE=env["NATIVE_QC_RUNTIME_ENV"],
            NATIVE_QC_TEMPLATE=next(iter(templates.values())),
        )
    checked = dict(env)
    if built:
        checked.update(built["environment"])
        if experiment.method == "acm":
            checked["NATIVE_POLICY_PAYLOAD"] = str(
                site.root / "baselines/acm/payload"
            )
    # Dependency sources may be read-only.
    checked["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [os.environ[key], "-m", "self_context.execution.probe", "native"],
        input=json.dumps(payload),
        env=checked,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode:
        raise runner.RunConfigurationError(
            "Native actor/environment import failed before launch: "
            + result.stderr[-3000:]
        )
    if json.loads(result.stdout.splitlines()[-1])["python"] < [3, 12]:
        raise runner.RunConfigurationError(
            "Native interpreter requires Python 3.12"
        )


def check_policy(source: Path, env: dict[str, str]) -> None:
    """Import a policy with network connections disabled."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "self_context.execution.probe",
            "policy",
            "--source",
            str(source),
        ],
        env=dict(env, PYTHONDONTWRITEBYTECODE="1"),
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode:
        raise runner.RunConfigurationError(
            "Native policy import/interface check failed: "
            + result.stderr[-3000:]
        )
