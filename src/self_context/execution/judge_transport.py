"""Run-owned QC judge transport, host-only upstream auth, and observed usage."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from ..config import Site
from ..network import Listener
from . import commands, security


def port_for(port: int, gate_port: int, selected: int | None = None) -> int:
    """Allocate the independent judge transport's configured listener port."""
    candidate = selected or ((max(port, gate_port) % 65535) + 1)
    while candidate in {port, gate_port}:
        candidate = candidate % 65535 + 1
    return candidate


def configure(env: dict[str, str], site: Site, port: int) -> None:
    """Route judge traffic through its own authenticated run-local transport."""
    listener = Listener.for_sandbox(
        port,
        os.environ.get(
            "NATIVE_ADVERTISE_HOST", "unconfigured-advertise-host.invalid"
        ),
    )
    security.actor_key(site.api_key)
    key = security.actor_key(os.environ.get("JUDGE_API_KEY", ""))
    env.update(
        JUDGE_BASE_URL=listener.local_api_url,
        JUDGE_API_KEY=key,
        NATIVE_JUDGE_BASE_URL=listener.public_api_url,
        NATIVE_JUDGE_PORT=str(port),
        NATIVE_JUDGE_UPSTREAM=site.judge_base_url or site.model_base_url,
    )


def command(env: dict[str, str], output: Path) -> list[str]:
    """Build the judge-only byte-preserving transport command."""
    listener = Listener.for_sandbox(
        int(env["NATIVE_JUDGE_PORT"]),
        os.environ.get(
            "NATIVE_ADVERTISE_HOST", "unconfigured-advertise-host.invalid"
        ),
    )
    argv = commands.transport(env["NATIVE_JUDGE_UPSTREAM"], listener, output)
    argv[argv.index("--trace-full") + 1] = str(output / "judge-wire.full.jsonl")
    return argv


def service_environment(env: dict[str, str]) -> dict[str, str]:
    # Read only here; never place the host judge secret in actor/verifier
    # configs.
    """Build the judge process's isolated credential environment."""
    return dict(
        env,
        MODEL_API_KEY=os.environ.get("JUDGE_API_KEY", "EMPTY"),
        GATEWAY_API_KEY=os.environ.get("GATEWAY_API_KEY", ""),
        SELF_CONTEXT_TRANSPORT_ROLE="judge",
    )


def summary(path: Path) -> dict:
    """Read the judge transport's recorded calls and actual token usage."""
    starts, finished, responses = set(), {}, []
    malformed = 0
    present = path.is_file()
    if present:
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
                cid = row["call_id"]
                if row["phase"] == "request":
                    starts.add(cid)
                elif row["phase"] in {"response", "error"}:
                    finished[cid] = row
            except (ValueError, KeyError, TypeError):
                malformed += 1
    responses = [row for row in finished.values() if row["phase"] == "response"]

    def number(value):
        """Read a finite numeric value from recorded judge usage."""
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
        )

    def tokens(field):
        """Sum provider token counts without double counting caches."""
        values = []
        for row in finished.values():
            response = row.get("response")
            usage = (
                response.get("usage") if isinstance(response, dict) else None
            )
            value = usage.get(field) if isinstance(usage, dict) else None
            if number(value):
                values.append(value)
        known = sum(values) if values else None
        complete = bool(starts) and len(values) == len(starts) and not malformed
        return known if complete else None, known, len(values)

    prompt, observed_prompt, np = tokens("prompt_tokens")
    completion, observed_completion, nc = tokens("completion_tokens")
    availability = (
        "complete"
        if prompt is not None and completion is not None
        else "partial"
        if np or nc
        else "not_called"
        if present and not starts and not malformed
        else "unknown"
    )
    return {
        "source": path.name,
        "availability": availability,
        "requests": len(starts),
        "responses": len(responses),
        "failed_requests": sum(
            row["phase"] == "error" for row in finished.values()
        ),
        "http_error_responses": sum(
            row.get("status", 0) >= 400 for row in responses
        ),
        "incomplete_requests": len(starts - finished.keys()),
        "incomplete_responses": sum(
            row["phase"] == "error" and row.get("status") is not None
            for row in finished.values()
        ),
        "malformed_records": malformed,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "observed_prompt_tokens": observed_prompt,
        "observed_completion_tokens": observed_completion,
        "responses_with_prompt_usage": np,
        "responses_with_completion_usage": nc,
    }


def publish_usage(output: Path) -> dict:
    """Publish actual judge usage separately from actor accounting."""
    path = output / "usage.json"
    usage = json.loads(path.read_text()) if path.is_file() else {}
    usage.setdefault(
        "actor",
        {
            "availability": "not_aggregated",
            "source": "actor trajectory artifacts",
        },
    )
    usage.setdefault(
        "management",
        {
            "availability": "not_aggregated",
            "source": "context-policy trajectory artifacts",
        },
    )
    usage["judge"] = summary(output / "judge-wire.full.jsonl")
    path.write_text(json.dumps(usage, indent=2) + "\n")
    return usage["judge"]
