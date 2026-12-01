"""Stage the ACM payload without importing Harbor or an actor."""

from __future__ import annotations

import shutil
from pathlib import Path

PAYLOAD_FILES = ("harbor_acm.py", "harbor_hooked_agent.py")
PAYLOAD_IMPORTS = (
    "litellm",
    "openai",
    "pydantic",
    "jinja2",
    "minisweagent.agents.interactive",
    "minisweagent.exceptions",
    "minisweagent.models.litellm_model",
    "minisweagent.models.utils.actions_toolcall",
    "minisweagent.models.utils.content_string",
)
AGENT_PINS = {
    "mini-swe-agent": "2.4.6",
    "litellm": "1.86.2",
    "openai": "2.53.0",
    "pydantic": "2.12.5",
}


def validate_payload(directory: str | Path) -> Path:
    """Require both modules in a standalone local payload directory."""
    path = Path(directory).resolve()
    for name in PAYLOAD_FILES:
        source = path / name
        if source.is_symlink() or not source.is_file():
            raise FileNotFoundError(f"Missing ACM payload source: {source}")
    return path


def stage_payload(destination: str | Path) -> Path:
    """Create one new run-owned directory for NATIVE_POLICY_PAYLOAD."""
    source = validate_payload(Path(__file__).with_name("payload"))
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    for name in PAYLOAD_FILES:
        shutil.copy2(source / name, destination / name)
    return validate_payload(destination)
