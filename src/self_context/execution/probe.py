"""Validate interfaces in isolated, network-disabled interpreters."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import socket
import sys
from pathlib import Path
from typing import Any


def disable_network() -> None:
    """Reject outbound socket connections during interface imports."""

    def forbidden(*args: Any, **kwargs: Any) -> None:
        """Reject a network operation attempted by an imported interface."""
        raise RuntimeError("network disabled in import preflight")

    socket.socket.connect = forbidden
    socket.socket.connect_ex = forbidden


def native(payload: dict[str, Any]) -> dict[str, Any]:
    """Import native classes and validate the installed Harbor job schema."""
    if payload.get("openclaw"):
        importlib.import_module("harnesses.qwenclawbench.runner")
    classes = []
    for path in payload["classes"]:
        module, name = path.split(":")
        cls = getattr(importlib.import_module(module), name)
        if not inspect.isclass(cls) or inspect.isabstract(cls):
            raise TypeError(f"Concrete class required: {path}")
        classes.append(cls)
    job = payload.get("job", {})
    if "job_name" in job:
        config = importlib.import_module("harbor.models.job.config").JobConfig
        normal = config.model_validate(job).model_dump()
        effective = (
            normal
            if "n_concurrent_trials" in normal
            else normal.get("orchestrator", {})
        )
        if (
            normal["n_attempts"] != 1
            or effective["n_concurrent_trials"] != job["n_concurrent_trials"]
            or effective["retry"]["max_retries"] != 0
        ):
            raise ValueError(
                "Installed Harbor did not retain the "
                "attempt/concurrency/retry contract"
            )
        actual, expected = (normal["environment"], job["environment"])
        if actual.get("import_path") != expected.get("import_path"):
            raise ValueError(
                "Installed Harbor discarded the environment import path"
            )
        if expected.get("type") == "docker" and actual.get("type") != "docker":
            raise ValueError(
                "Installed Harbor discarded the original Docker backend"
            )
        for cls, actor in zip(classes, job["agents"]):
            inspect.signature(cls).bind_partial(
                logs_dir="/tmp/interface-only-not-created",
                model_name=actor.get("model_name"),
                **actor.get("kwargs", {}),
            )
        importlib.import_module("harbor.cli.main")
    return {
        "python": list(sys.version_info[:2]),
        "classes": [cls.__name__ for cls in classes],
    }


def policy(source: Path) -> None:
    """Import a policy module and validate its async session interface."""
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location("_policy_preflight", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load policy source: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not inspect.isclass(
        module.NativeSession
    ) or not inspect.iscoroutinefunction(module.NativeSession.handle):
        raise TypeError("Policy must expose NativeSession with async handle")
    if not callable(module.get_tokenizers):
        raise TypeError("Policy must expose get_tokenizers")


def main() -> None:
    """Run the selected local interface probe with networking disabled."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["native", "policy"])
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    disable_network()
    if args.kind == "native":
        print(json.dumps(native(json.load(sys.stdin))))
    else:
        if args.source is None:
            parser.error("policy probe requires --source")
        policy(args.source)


if __name__ == "__main__":
    main()
