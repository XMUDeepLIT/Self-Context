"""BCP CLM host-Docker resources and the explicit AgentENV alternative."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

from .. import runner
from ..config import Site
from ..network import validate_sandbox_url
from . import resources, settings
from .model import RunPlan


def requirements(plan: RunPlan, site: Site) -> None:
    """Add the BCP dataset, tokenizer, search, and backend resources."""
    backend = settings.bcp_backend()
    plan["backend"] = backend
    resources.require_environment(
        plan, "BCP_SEARCH_URL", "canonical BCP corpus service"
    )
    if backend == "agentenv":
        if os.environ.get("BCP_SEARCH_URL"):
            validate_sandbox_url(os.environ["BCP_SEARCH_URL"])
        for key in (
            "E2B_API_URL",
            "E2B_SANDBOX_URL",
            "E2B_API_KEY",
            "AGENTENV_OWNER",
        ):
            resources.require_environment(
                plan, key, "explicit optional BCP AgentENV transport"
            )
        resources.require_file(
            plan,
            site.root / "harnesses/native/agentenv16.py",
            "CLM Harbor 0.16.1 AgentENV adapter",
        )
    else:
        resources.require_file(
            plan,
            shutil.which("docker") or "${DOCKER_CLI}",
            "host Docker CLI with Compose",
        )
        resources.require_file(
            plan, docker_socket(), "local host Docker daemon socket", "socket"
        )
    evidence = os.environ.get("BCP_CLM_RUNTIME_EVIDENCE")
    if evidence:
        resources.require_file(
            plan, evidence, "supplied BCP runtime provenance"
        )


def docker_socket() -> Path:
    """Resolve the host Docker socket used only by the BCP CLM backend."""
    endpoint = os.environ.get("DOCKER_HOST", "unix:///var/run/docker.sock")
    parsed = urlsplit(endpoint)
    if parsed.scheme != "unix" or parsed.netloc or (not parsed.path):
        raise runner.RunConfigurationError(
            "Original BCP CLM requires a local host Docker daemon, not a "
            "remote engine"
        )
    return Path(parsed.path)


def check_docker_tools() -> None:
    """Check Docker Compose locally without contacting its daemon."""
    result = subprocess.run(
        ["docker", "compose", "version"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode:
        raise runner.RunConfigurationError(
            "Host Docker Compose plugin is required: " + result.stderr[-3000:]
        )
