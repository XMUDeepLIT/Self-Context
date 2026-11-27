"""Redacted run records, source hashes, and status persistence."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import Site
from ..engine.proxy.native_history import HISTORY_SCHEMA
from .model import RunPlan

SECRET = re.compile(
    "key|token$|password|secret|authorization|credential", re.IGNORECASE
)


# Keep the established manifest-helper keyword interface.
# pylint: disable-next=unused-argument
def public_environment(env: dict[str, str], site: Site) -> dict[str, str]:
    """Select non-secret launch settings for the run manifest."""
    prefixes = (
        "SELF_CONTEXT_",
        "REACT_",
        "SELF_CONTEXT_",
        "BCP_",
        "TEP_",
        "MODEL_",
        "RUN_",
        "FOLD_",
        "NB_",
        "NATIVE_",
    )
    return {
        key: (
            "<redacted>"
            if SECRET.search(key)
            and (not key.endswith(("TOKENIZER", "TOKENIZER_ROOT")))
            else value
        )
        for (key, value) in env.items()
        if key.startswith(prefixes) or key == "PYTHONPATH"
    }


def redact(value) -> Any:
    """Replace credential values before publishing process diagnostics."""
    if isinstance(value, dict):
        return {
            key: (
                "<redacted>"
                if SECRET.search(key)
                and isinstance(item, str)
                and (not key.endswith(("TOKENIZER", "TOKENIZER_ROOT")))
                else redact(item)
            )
            for (key, item) in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        value = re.sub("(https?://)[^/\\s]*@", "\\1<redacted>@", value)
        value = re.sub("(https?://[^\\s?]+)\\?[^\\s]+", "\\1?<redacted>", value)
    return value


def source_hashes(site: Site, plan: RunPlan) -> dict[str, str]:
    """Record the local source files used by this experiment."""
    files = {path for path in (site.root / "src").rglob("*.py")}
    files.update(
        Path(item["path"])
        for item in plan["resources"]
        if item["kind"] == "file"
        and item["available"]
        and ("RUNTIME_ENV" not in item["purpose"].upper())
        and ("credential" not in item["purpose"])
    )
    return {
        str(path.relative_to(site.root))
        if path.is_relative_to(site.root)
        else f"external:{path.name}": (
            hashlib.sha256(path.read_bytes()).hexdigest()
        )
        for path in sorted(files)
        if path.is_file()
    }


@dataclass
class RunRecord:
    """Persist the run's manifest and terminal status."""

    path: Path
    data: dict[str, Any]

    @classmethod
    def open(cls, site: Site, plan: RunPlan, output: Path) -> RunRecord:
        """Load the prepared manifest and attach validated launch details."""
        path = output / "run.json"
        data = json.loads(path.read_text())
        data.update(
            history_schema=HISTORY_SCHEMA,
            commands=plan["commands"],
            resources=plan["resources"],
            environment=plan["environment"],
            source_hashes=source_hashes(site, plan),
            budgets=plan["budgets"],
            full_trajectory_requested=True,
        )
        return cls(path, data)

    def save(self, status: str) -> None:
        """Save the current status with credential values redacted."""
        self.data["status"] = status
        self.path.write_text(
            json.dumps(redact(self.data), indent=2) + "\n", encoding="utf-8"
        )
