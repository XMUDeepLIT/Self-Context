"""Check SPELL's explicit native runtime assets without importing Harbor."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def resource_requirements(
    environment: Mapping[str, str] | None = None,
    bundle_path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Report native resources without loading the actor."""
    environment = os.environ if environment is None else environment
    bundle = (
        Path(bundle_path)
        if bundle_path
        else Path(__file__).parent / "bundle/spell-bundle.tar"
    )
    shim = (
        Path(environment["SELF_CONTEXT_SHIM"])
        if environment.get("SELF_CONTEXT_SHIM")
        else None
    )
    return {
        "bundle": {"path": str(bundle), "available": bundle.is_file()},
        "shim": {
            "path": str(shim) if shim else None,
            "available": bool(
                shim and shim.is_dir() and (shim / "musl_shim.sh").is_file()
            ),
        },
        "api_base": {
            "available": bool(environment.get("SELF_CONTEXT_API_BASE"))
        },
        "credential": {"available": bool(environment.get("OPENAI_API_KEY"))},
    }


def validate_resources(
    environment: Mapping[str, str] | None = None,
    bundle_path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Require the native bundle, shim, endpoint, and credential."""
    resources = resource_requirements(environment, bundle_path)
    missing = [name for name, row in resources.items() if not row["available"]]
    if missing:
        raise ValueError(
            "Missing SPELL native resources: " + ", ".join(missing)
        )
    return resources
