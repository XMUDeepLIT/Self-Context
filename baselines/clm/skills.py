"""Prepare a run-owned BCP skill for the pinned CLM SkillMount installer."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from urllib.parse import urlsplit

SKILL_FILES = ("_bcp_call.py", "SKILL.md", "search", "get_document", "finish")
ENDPOINT_ASSIGNMENT = 'URL = os.environ["BCP_SEARCH_URL"]'


def validate_search_url(value: str) -> str:
    """Accept an explicit HTTP service URL without credentials or query data."""
    parsed = urlsplit(value)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or any(c.isspace() for c in value)
    ):
        raise ValueError(
            "BCP_SEARCH_URL must be an HTTP(S) base URL "
            "without credentials, query, or fragment"
        )
    _ = parsed.port
    return value.rstrip("/")


def stage_skill(destination: str | Path, search_url: str) -> Path:
    """Bind only the endpoint in a new copy; tool-operation AST stays unchanged.

    Pass the returned directory as ClmAgent(skill_dirs=str(path)). SkillMount
    uploads the directory and adds its executables to sandbox PATH. Endpoint
    binding survives sandboxes that do not forward host environment variables.
    """
    endpoint = validate_search_url(search_url)
    source = Path(__file__).with_name("bcp_skill")
    caller = (source / "_bcp_call.py").read_text()
    if caller.count(ENDPOINT_ASSIGNMENT) != 1:
        raise ValueError("BCP skill endpoint assignment changed")
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    for name in SKILL_FILES:
        path = source / name
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(path)
        shutil.copy2(path, destination / name)
    (destination / "_bcp_call.py").write_text(
        caller.replace(ENDPOINT_ASSIGNMENT, "URL = " + json.dumps(endpoint), 1)
    )
    return destination
