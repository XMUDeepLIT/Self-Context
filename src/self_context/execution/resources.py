"""Describe local prerequisites without remote probes."""

from __future__ import annotations

import os
from pathlib import Path

from .model import Resource, RunPlan


def describe(path: str | Path, purpose: str, kind: str = "file") -> Resource:
    """Inspect a local resource without probing any remote service."""
    value = str(path)
    exists = (
        False
        if "${" in value
        else Path(value).is_dir()
        if kind == "directory"
        else Path(value).is_socket()
        if kind == "socket"
        else Path(value).is_file()
    )
    return {
        "path": value,
        "purpose": purpose,
        "kind": kind,
        "available": exists,
    }


def require_environment(plan: RunPlan, key: str, purpose: str) -> None:
    """Add a named launch input and its availability to the plan."""
    plan["required_environment"].append(
        {
            "name": key,
            "purpose": purpose,
            "available": bool(os.environ.get(key)),
        }
    )


def require_file(
    plan: RunPlan, path: str | Path, purpose: str, kind: str = "file"
) -> None:
    """Add a required local file, directory, or socket to the plan."""
    plan["resources"].append(describe(path, purpose, kind))
