"""Fail-closed validation of independently attested TB project test inputs."""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath

from harnesses.native.tb_actor_attestations import ATTESTATIONS


def _relative(value):
    """Accept only canonical portable relative paths."""
    path = PurePosixPath(value)
    if (
        not value
        or not path.parts
        or path.is_absolute()
        or path.as_posix() != value
        or any(part in {"..", "."} or ":" in part for part in path.parts)
        or "\\" in value
    ):
        raise ValueError("Unsafe TB fixture attestation path")
    return path


def _linked(path):
    """Treat Windows directory junctions as links as well as symlinks."""
    return path.is_symlink() or (
        hasattr(path, "is_junction") and path.is_junction()
    )


def _ordinary(task, relative):
    """Reject links at every component, including the task directory itself."""
    current = task
    if _linked(current) or not current.is_dir():
        raise ValueError("TB fixture task must be an ordinary directory")
    for part in relative.parts:
        current = current / part
        if _linked(current):
            raise ValueError(f"Symlink in TB fixture binding: {relative}")
    return current


def _verify_file(task, relative, fingerprint, *, require_size=True):
    """Match both bytes and size without executing any task code."""
    path = _ordinary(task, relative)
    if not path.is_file():
        raise ValueError(f"Missing/non-file TB fixture binding: {relative}")
    raw = path.read_bytes()
    expected = {"sha256": hashlib.sha256(raw).hexdigest()}
    if require_size or "size" in fingerprint:
        expected["size"] = len(raw)
    if fingerprint != expected:
        raise ValueError(f"TB fixture fingerprint mismatch: {relative}")


def verified_project_tests(task: Path):
    """Return only tests directories bound to a packaged task attestation.

    There is deliberately no manifest-path or allow flag in the public API.
    Registered tasks must retain their complete fixture trees and supplied
    source bindings (at least Dockerfile), even if no tests node remains.
    """
    entry = ATTESTATIONS.get(task.name)
    if entry is None:
        return set()
    bindings = entry["bindings"]
    required = {"environment/Dockerfile"}
    if not required.issubset(bindings) or not entry["fixtures"]:
        raise ValueError("Incomplete packaged TB fixture attestation")
    for name, fingerprint in bindings.items():
        _verify_file(task, _relative(name), fingerprint, require_size=False)
    allowed = set()
    for name, fixture in entry["fixtures"].items():
        relative = _relative(name)
        if relative.parts[0] != "environment" or relative.name != "tests":
            raise ValueError("TB fixture must be an environment tests tree")
        root = _ordinary(task, relative)
        if not root.is_dir():
            raise ValueError(f"Missing TB project fixture: {relative}")
        expected = set()
        for filename, fingerprint in fixture["files"].items():
            child = _relative(filename)
            _verify_file(task, relative / child, fingerprint)
            expected.add(child.as_posix())
            expected.update(
                parent.as_posix()
                for parent in child.parents
                if parent != PurePosixPath(".")
            )
        actual = set()
        for path in root.rglob("*"):
            if _linked(path) or not (path.is_dir() or path.is_file()):
                raise ValueError(f"Non-ordinary TB fixture entry: {path}")
            actual.add(path.relative_to(root).as_posix())
        if actual != expected or not fixture["files"]:
            raise ValueError(f"TB project fixture tree mismatch: {relative}")
        allowed.add(root)
        allowed.update(path for path in root.rglob("*") if path.is_dir())
    return {path for path in allowed if path.name == "tests"}
