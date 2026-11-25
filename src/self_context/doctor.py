"""Read-only local readiness checks; connections require explicit --live."""

from __future__ import annotations

import os
import re
import runpy
import shutil
import socket
import subprocess
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from .config import Site
from .experiments import Experiment


def _row(group, name, status, detail):
    return {"group": group, "name": name, "status": status, "detail": detail}


def _uv_check(root):
    """Check the installed uv against the release's explicit minimum offline."""
    uv = shutil.which("uv")
    if not uv:
        return _row(
            "Runtime",
            "uv",
            "optional-unconfigured",
            "Install uv to use the documented uv sync workflow.",
        )
    try:
        with (root / "pyproject.toml").open("rb") as stream:
            requirement = tomllib.load(stream)["tool"]["uv"]["required-version"]
        minimum = re.fullmatch(r">=([0-9]+)\.([0-9]+)\.([0-9]+)", requirement)
        if not minimum:
            raise ValueError(
                "Unsupported uv required-version; expected >=X.Y.Z"
            )
        result = subprocess.run(
            [uv, "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if result.returncode:
            raise ValueError(f"uv --version exited {result.returncode}")
        version = re.fullmatch(
            r"uv ([0-9]+)\.([0-9]+)\.([0-9]+)(?:\s.*)?", result.stdout.strip()
        )
        if not version:
            raise ValueError("Could not parse uv --version output")
        actual = tuple(map(int, version.groups()))
        required = tuple(map(int, minimum.groups()))
        if actual < required:
            raise ValueError(
                f"uv {".".join(map(str, actual))} is too old; "
                f"requires {requirement}"
            )
        return _row(
            "Runtime",
            "uv",
            "ready",
            f"uv {".".join(map(str, actual))} "
            f"(requires {requirement}); {uv}",
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        return _row(
            "Runtime",
            "uv",
            "blocker",
            f"{exc}. Run uv self update (or update uv with its installer), "
            "then rerun doctor.",
        )


def _model_checks(site, selected, explicit):
    # Reuse the same pinned metadata/hash validator as preparation scripts.
    validator = runpy.run_path(str(site.root / "scripts/validate_model.py"))
    inventory = validator["models"]()
    rows = []
    for key, model in inventory.items():
        if explicit and key != selected:
            continue
        directory = site.model_dir / Path(model["directory"]).name
        if (
            not directory.exists()
            and (site.model_dir / model["directory"]).exists()
        ):
            directory = site.model_dir / model["directory"]
        configured = explicit or "MODEL_DIR" in os.environ or directory.exists()
        if not configured:
            rows.append(
                _row(
                    "Models",
                    key,
                    "optional-unconfigured",
                    "No local checkpoint; offline quick_start.py needs none.",
                )
            )
            continue
        try:
            validator["validate"](directory, model)
            detail = f"Checkpoint, tokenizer and manifest verified: {directory}"
            status = "ready"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            status = "blocker"
            detail = (
                f"{exc}. Prepare with scripts/download_models.py or "
                "scripts/adopt_model.py; see docs/models.md."
            )
        rows.append(_row("Models", key, status, detail))
    tokenizer = os.environ.get("SELF_CONTEXT_TOKENIZER")
    if tokenizer:
        try:
            # Full model metadata validation also checks tokenizer vocabulary,
            # special tokens, generation config and shard index completeness.
            validator["inspect_metadata"](Path(tokenizer), metadata_only=True)
            rows.append(_row("Models", "context tokenizer", "ready", tokenizer))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            rows.append(
                _row(
                    "Models",
                    "context tokenizer",
                    "blocker",
                    f"{exc}. Prepare a complete local model tokenizer; "
                    "see scripts/download_models.py --help.",
                )
            )
    else:
        rows.append(
            _row(
                "Models",
                "context tokenizer",
                "optional-unconfigured",
                "No SELF_CONTEXT_TOKENIZER; demo reports characters and "
                "character-based token estimates.",
            )
        )
    return rows


def _check_bcp(site):
    # Same safe artifact checks as scripts/check_bcp.py, without loading pickle.
    from .data.bcp import (  # pylint: disable=import-outside-toplevel
        check_offsets,
        check_tasks,
        check_tokenizer,
        provenance,
        read_rows,
        sha256,
    )

    build = site.data_dir / "bcp/build"
    expected = provenance()["expected"]
    check_tasks(read_rows(build / "tasks830.jsonl"), expected)
    tokenizer = Path(
        os.environ.get("BCP_TOKENIZER", str(site.model_dir / "Qwen3-8B"))
    )
    check_tokenizer(tokenizer)
    if (
        sha256(build / "corpus_offsets.json")
        != expected["corpus_offsets_sha256"]
    ):
        raise ValueError("Corpus offset table checksum mismatch")
    check_offsets(build, expected)
    if not (build / "bm25.pkl").is_file():
        raise ValueError(
            "missing bm25.pkl; run scripts/prepare_bcp.py --stage index"
        )


def _benchmark_checks(site, benchmark, model, method):
    # Load benchmark machinery only for explicitly requested preflight checks.
    # pylint: disable=import-outside-toplevel
    from .execution.planning import plan_launch
    from .execution.preflight import check
    # pylint: enable=import-outside-toplevel

    experiment = Experiment(model, benchmark, method, 0)
    rows = []
    if benchmark == "bcp":
        try:
            _check_bcp(site)
            rows.append(
                _row(
                    "Benchmark",
                    "bcp artifacts",
                    "ready",
                    "check_bcp artifact/tokenizer identities matched "
                    "(no pickle load).",
                )
            )
        except (OSError, ValueError, KeyError, ImportError) as exc:
            rows.append(
                _row(
                    "Benchmark",
                    "bcp artifacts",
                    "blocker",
                    f"{exc}. Run scripts/prepare_bcp.py --help and "
                    "scripts/check_bcp.py --help; see docs/browsecomp-plus.md.",
                )
            )
    try:
        plan = plan_launch(experiment, site)
        # This is launch's own local preflight, including check_native's
        # network-disabled import subprocess. It does not reserve output or
        # start a service/container. Probe subprocesses disable bytecode too.
        check(plan, experiment, site)
        rows.append(
            _row(
                "Benchmark",
                benchmark,
                "ready",
                "Launch preflight passed, including native imports "
                "where required.",
            )
        )
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        ImportError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        rows.append(
            _row(
                "Benchmark",
                benchmark,
                "blocker",
                f"{exc}. Prepare the listed resources/environment; see "
                "docs/running.md and scripts/prepare_*.py --help. "
                "No run was started.",
            )
        )
    return rows


def _gateway_check(live):
    host = os.environ.get("POLICY_PROXY_HOST", "127.0.0.1")
    port = int(os.environ.get("POLICY_PROXY_PORT", "8420"))
    if not 1 <= port <= 65535:
        raise ValueError("POLICY_PROXY_PORT must be between 1 and 65535")
    if not live:
        return _row(
            "Services",
            "gateway socket",
            "optional-unconfigured",
            f"{host}:{port}: not connected (use --live for TCP availability).",
        )
    try:
        with socket.create_connection((host, port), timeout=2):
            pass
        return _row(
            "Services",
            "gateway socket",
            "ready",
            f"{host}:{port} accepts TCP; protocol/model health not probed.",
        )
    except OSError:
        return _row(
            "Services",
            "gateway socket",
            "optional-unconfigured",
            f"{host}:{port} not accepting TCP. "
            "Run-owned gateways start only during run.",
        )


def diagnose(
    *,
    benchmark=None,
    model="qwen36",
    method="self-context",
    root=None,
    live=False,
):
    """Return grouped ready/optional-unconfigured/blocker rows without writes.

    No HTTP model requests are ever made. ``live`` only permits a gateway TCP
    connection; default checks inspect files and local preflight configuration.
    """
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        rows = [
            _row(
                "Runtime",
                "Python",
                "ready" if sys.version_info >= (3, 12) else "blocker",
                f"{sys.version.split()[0]} (requires >=3.12)",
            )
        ]
        try:
            site = Site.from_environment(root)
            rows.append(_uv_check(site.root))
            rows.extend(_model_checks(site, model, benchmark is not None))
            # Parse URLs locally only; no upstream API is called even with live.
            parsed = urlsplit(site.model_base_url)
            rows.append(
                _row(
                    "Services",
                    "model endpoint",
                    "ready"
                    if "MODEL_BASE_URL" in os.environ
                    else "optional-unconfigured",
                    f"{parsed.scheme}://{parsed.netloc}{parsed.path} "
                    "(configuration only; never a paid model probe)",
                )
            )
            rows.append(_gateway_check(live))
            if benchmark:
                rows.extend(_benchmark_checks(site, benchmark, model, method))
            else:
                rows.append(
                    _row(
                        "Benchmark",
                        "preflight",
                        "optional-unconfigured",
                        "Select --benchmark bcp|tb21|qwenclaw to check "
                        "launch prerequisites.",
                    )
                )
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            ImportError,
        ) as exc:
            rows.append(_row("Configuration", "site", "blocker", str(exc)))
        return {
            "status": "FAIL"
            if any(r["status"] == "blocker" for r in rows)
            else "OK",
            "live": live,
            "checks": rows,
        }
    finally:
        sys.dont_write_bytecode = previous


def format_checklist(report):
    """Render stable aligned groups, leaving other CLI commands as JSON."""
    lines = [
        "Self-Context doctor (read-only; "
        + ("TCP checks enabled)" if report["live"] else "offline)")
    ]
    group = None
    for row in report["checks"]:
        if row["group"] != group:
            group = row["group"]
            lines.append(f"\n{group}")
        lines.append(f"  {row["status"]:<23} {row["name"]:<18} {row["detail"]}")
    lines.append("\nResult: " + report["status"])
    return "\n".join(lines)
