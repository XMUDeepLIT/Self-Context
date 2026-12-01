#!/usr/bin/env python3
"""Scan release files for private and generated artifacts."""

import argparse
import json
import os
import re
from pathlib import Path
from typing import NotRequired, TypedDict

IGNORED = {"__pycache__", ".pytest_cache", ".ruff_cache", ".git"}
PRIVATE_DIRS = {
    "outputs",
    "jobs",
    "workspaces",
    "node_modules",
    ".venv",
    "models",
}
CREDENTIAL = re.compile(
    "(?:(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16}|ghp_[A-Za-"
    "z0-9]{30,}|(?<![A-Za-z0-9_-])(?:github_pat_[A-Za-z0-9_]{30,}|"
    "hf_[A-Za-z0-9]{25,}|e2b_[A-Za-z0-9_-]{20,})|"
    "-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
    "(?i:(?:api_key|token|password|secret))\\s*[:=]\\s*['\\\"][A"
    "-Za-z0-9_+/=-]{24,}['\\\"])"
)
WEIGHTS = {".safetensors", ".pt", ".pth", ".bin"}
# Keep the retired identifier out of the source payload, including this gate.
# Keep this sentinel assembled so the gate does not flag itself.
RETIRED_IDENTIFIER = "".join(("tree", "flow"))  # noqa: FLY002
INTERNAL_PATH = re.compile(r"/(?:fs|nvme)/[^\s\"'`]+")
PRIVATE_ADDRESS = re.compile(
    r"(?<![\d.])(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|"
    r"172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})(?![\d.])"
)


class ReleaseProblem(TypedDict):
    """A source file needing attention before distribution."""

    path: str
    reason: str
    line: NotRequired[int]


class ReleaseReport(TypedDict):
    """Source inventory and detected private or generated artifacts."""

    status: str
    files_checked: int
    problems: list[ReleaseProblem]


def inspect(root: Path) -> ReleaseReport:
    """Scan release files without printing potential credential values.

    Args:
        root: Directory containing the source distribution.

    Returns:
        File count and a list of paths requiring review.
    """
    if not root.is_dir():
        return {
            "status": "FAIL",
            "files_checked": 0,
            "problems": [
                {"path": str(root), "reason": "Release root is not a directory"}
            ],
        }
    problems: list[ReleaseProblem] = []
    checked = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        kept_dirs: list[str] = []
        base = Path(dirpath)
        for name in dirnames:
            if name in IGNORED:
                continue
            path = base / name
            relative = path.relative_to(root)
            if RETIRED_IDENTIFIER in relative.as_posix().casefold():
                problems.append(
                    {
                        "path": str(relative),
                        "reason": "Retired project identifier in path",
                    }
                )
            if path.is_symlink():
                problems.append(
                    {
                        "path": str(relative),
                        "reason": "Symlink in source release",
                    }
                )
                continue
            if name in PRIVATE_DIRS:
                problems.append(
                    {
                        "path": str(relative),
                        "reason": "Runtime artifact directory",
                    }
                )
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs

        for name in filenames:
            if name in IGNORED:
                continue
            path = base / name
            relative = path.relative_to(root)
            if RETIRED_IDENTIFIER in relative.as_posix().casefold():
                problems.append(
                    {
                        "path": str(relative),
                        "reason": "Retired project identifier in path",
                    }
                )
            if path.is_symlink():
                problems.append(
                    {
                        "path": str(relative),
                        "reason": "Symlink in source release",
                    }
                )
                continue
            if not path.is_file():
                continue
            checked += 1
            if path.suffix in WEIGHTS or path.name.endswith(".jsonl.gz"):
                problems.append(
                    {
                        "path": str(relative),
                        "reason": "Weights or compressed run data",
                    }
                )
            if path.name.startswith(".env") and path.name != ".env.example":
                problems.append(
                    {
                        "path": str(relative),
                        "reason": "Private environment file",
                    }
                )
            if path.stat().st_size > 5_000_000:
                problems.append(
                    {
                        "path": str(relative),
                        "reason": "Review file larger than 5 MB",
                    }
                )
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if RETIRED_IDENTIFIER in line.casefold():
                    problems.append(
                        {
                            "path": str(relative),
                            "line": number,
                            "reason": "Retired project identifier in text",
                        }
                    )
                if INTERNAL_PATH.search(line) or PRIVATE_ADDRESS.search(line):
                    problems.append(
                        {
                            "path": str(relative),
                            "line": number,
                            "reason": (
                                "Internal infrastructure reference; "
                                "value withheld"
                            ),
                        }
                    )
                if CREDENTIAL.search(line):
                    problems.append(
                        {
                            "path": str(relative),
                            "line": number,
                            "reason": (
                                "Possible embedded credential; value withheld"
                            ),
                        }
                    )
    return {
        "status": "PASS" if not problems else "FAIL",
        "files_checked": checked,
        "problems": problems,
    }


def main() -> int:
    """Print the source inventory and return a nonzero status for problems."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    report = inspect(args.root.resolve())
    print(json.dumps(report, indent=2))
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
