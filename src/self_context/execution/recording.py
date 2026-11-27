"""Validate recording separately from verifier grades."""

from __future__ import annotations

import base64
import binascii
import json
import math
from pathlib import Path
from typing import Any

from ..engine.proxy.native_history import HISTORY_SCHEMA
from ..experiments import Experiment
from . import judge_transport, settings


def validate(experiment: Experiment, output: Path) -> dict[str, Any]:
    """Check actual artifacts after execution."""
    # Recording inspection is optional during launch planning.
    # pylint: disable-next=import-outside-toplevel
    from ..traces import check_full_trace, read_jsonl

    manifest = json.loads((output / "run.json").read_text())
    expected = {
        key: getattr(experiment, key)
        for key in ("model", "benchmark", "method", "seed")
    }
    actual = {key: manifest.get(key) for key in expected}
    if actual != expected:
        raise ValueError(
            "Recording run identity does not match requested experiment"
        )
    if manifest.get("history_schema") != HISTORY_SCHEMA:
        raise ValueError("Incompatible history runtime/schema in run.json")
    evidence = {"requested": True, "validated": True, "files": []}
    native_rows = []
    if (
        settings.uses_installed_actor(experiment)
        and experiment.benchmark != "bcp"
    ):
        # Recording inspection is optional during launch planning.
        # pylint: disable-next=import-outside-toplevel
        from harnesses.native.results import extract_native_results

        rows = extract_native_results(
            output / "native",
            "terminal-bench"
            if experiment.benchmark == "tb21"
            else "qwenclawbench",
            settings.method_folder(experiment.method),
            require_trajectories=True,
        )
        if not rows:
            raise ValueError("Missing installed-actor trajectory records")
        native_rows = rows
        evidence["files"] += [
            str(Path(file).relative_to(output))
            for row in rows
            for file in row["artifacts"]
        ]
    if experiment.method in settings.PROXY_METHODS or (
        experiment.benchmark == "bcp" and experiment.method == "acm"
    ):
        report = check_full_trace(output / "trace.full.jsonl.gz")
        if report["status"] != "PASS":
            raise ValueError(
                "Full proxy trajectory validation failed: " + json.dumps(report)
            )
        evidence["proxy"] = report
    if (
        experiment.benchmark == "bcp"
        and experiment.method not in settings.PROXY_METHODS | {"acm"}
        or (
            experiment.benchmark != "bcp"
            and experiment.method in {"acm", "spell"}
        )
    ):
        report = transport_summary(output / "transport.full.jsonl")
        if report["pending_requests"]:
            # Without request-to-trial attribution, only a single independently
            # verified interrupted native actor can own an unfinished exchange.
            interrupted = {
                "AgentTimeoutError",
                "BudgetExceededError",
                "AgentBudgetExceededError",
                "ContextWindowExceededError",
                "OutputTokenExceededError",
                "ApiUsageLimitError",
            }
            own_pending = (
                len(native_rows) == 1
                and native_rows[0]["grade_complete"]
                and native_rows[0]["trajectory_complete"]
                and bool(native_rows[0]["artifacts"])
                and (native_rows[0].get("actor_exception") or {}).get(
                    "exception_type"
                )
                in interrupted
            )
            if not own_pending:
                raise ValueError(
                    "Pending actor request has unknown response; "
                    "complete transport recording required"
                )
            report["pending_context"] = (
                "single interrupted native actor; original grade and "
                "full native artifacts retained"
            )
        evidence["transport"] = report
        evidence["recording_state"] = report["state"]
        evidence["files"].append("transport.full.jsonl")
    if (
        experiment.benchmark == "bcp"
        and experiment.method in settings.PROXY_METHODS
    ):
        # Only explicit turn-client validation needs the observer machinery.
        # pylint: disable-next=import-outside-toplevel
        from ..engine.proxy.react_recording import validate_client_recording

        client_report = validate_client_recording(output / "client-recording")
        if client_report["status"] != "PASS":
            raise ValueError(
                "Full BCP client recording validation failed: "
                + json.dumps(client_report)
            )
        evidence["client"] = client_report
    if experiment.benchmark == "bcp":
        gate = output / "gate.full.jsonl"
        if not gate.is_file() or not list(read_jsonl(gate)):
            raise ValueError("Missing actual full BCP gate records")
        evidence["files"].append(str(gate.relative_to(output)))
    if experiment.method in {"self-compacting", "mem1", "context-folding"}:
        root = output / ("actor" if experiment.benchmark == "bcp" else "policy")
        files = [
            p
            for p in root.rglob("*.gz")
            if "request" in p.name
            or "response" in p.name
            or "traces" in p.parts
        ]
        if not files:
            raise ValueError(
                "Missing actual context-policy request/response trajectories"
            )
        evidence["files"] += [str(p.relative_to(output)) for p in files]
    if experiment.benchmark == "bcp" and experiment.method == "spell":
        traces = [
            p
            for p in output.rglob("spell-trace/*")
            if p.is_file() and p.stat().st_size
        ]
        if not traces:
            raise ValueError("Missing actual Spell BCP trace artifacts")
        evidence["files"] += [str(p.relative_to(output)) for p in traces]
    if experiment.benchmark == "qwenclaw":
        path = output / "judge-wire.full.jsonl"
        report = judge_transport.summary(path)
        if (
            not path.is_file()
            or report["malformed_records"]
            or report["incomplete_requests"]
        ):
            raise ValueError(
                "Missing or incomplete run-owned judge wire records"
            )
        evidence["judge"] = report
        evidence["files"].append(path.name)
    evidence["coverage_limitations"] = []
    if (
        experiment.benchmark == "qwenclaw"
        and not settings.uses_installed_actor(experiment)
    ):
        evidence["native_final_history_validated"] = False
        evidence["coverage_limitations"].append(
            "External QC final tool-complete harness histories are not proven "
            "by proxy/judge wire records"
        )
    if experiment.benchmark == "bcp":
        evidence["judge_full_transport_validated"] = False
        evidence["coverage_limitations"].append(
            "BCP Judge.grade caches/results do not establish full per-attempt "
            "judge transport recording"
        )
    return evidence


def _transport_payload(row: dict, field: str, *, required=False):
    """Decode a captured provider payload without filling missing usage."""
    value = row.get(field + "_bytes_b64")
    if value is None:
        if required:
            raise ValueError("Missing raw transport payload")
        return None
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, TypeError, binascii.Error):
        raise ValueError("Malformed raw transport payload") from None
    if field != "response_wire":
        try:
            parsed = json.loads(raw)
        except (ValueError, UnicodeError):
            parsed = None
        if parsed != row.get(field):
            raise ValueError("Decoded/raw transport payload mismatch")
    return raw


def transport_summary(path: Path) -> dict[str, Any]:
    """Group journal events into completed and pending exchanges."""
    # Recording inspection is optional during launch planning.
    # pylint: disable-next=import-outside-toplevel
    from ..traces import read_jsonl

    exchanges = {}
    request_events = response_events = error_events = 0
    for index, row in enumerate(read_jsonl(path)):
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("request"), dict)
            or not isinstance(row["request"].get("messages"), list)
        ):
            # Keep ValueError for the existing schema-validation API.
            raise ValueError(  # noqa: TRY004
                f"Missing full transparent transport request: {path}"
            )
        phase = row.get("phase", "response")
        if not isinstance(phase, str) or phase not in {
            "request",
            "response",
            "error",
        }:
            raise ValueError("Unknown transport journal phase")
        cid = row.get("call_id")
        if cid is None and phase == "response":
            cid = ("legacy", index)
        elif not isinstance(cid, str) or not cid:
            raise ValueError("Missing transport journal call_id")
        raw = _transport_payload(
            row, "request", required=phase in {"request", "error"}
        )
        state = exchanges.setdefault(cid, {"request": None, "terminal": None})
        if phase == "request":
            if state["request"] is not None or state["terminal"] is not None:
                raise ValueError("Duplicate or out-of-order transport request")
            state["request"] = row
            request_events += 1
            continue
        if state["terminal"] is not None:
            raise ValueError("Duplicate terminal transport event")
        start = state["request"]
        if start is not None and (
            raw is None
            or row["request_bytes_b64"] != start["request_bytes_b64"]
            or row.get("endpoint") != start.get("endpoint")
        ):
            raise ValueError("Transport request/terminal pairing mismatch")
        response_raw = _transport_payload(
            row, "response", required=start is not None or phase == "error"
        )
        _transport_payload(row, "response_wire")
        if phase == "error":
            error = row.get("error")
            if (
                not isinstance(error, dict)
                or not isinstance(error.get("type"), str)
                or error.get("complete_response_received") is not False
            ):
                raise ValueError(
                    "Missing explicit incomplete transport error evidence"
                )
            error_events += 1
        else:
            if response_raw is None and not isinstance(
                row.get("response"), dict
            ):
                raise ValueError(
                    f"Missing full transparent transport response: {path}"
                )
            response_events += 1
        status = row.get("status")
        if status is not None and (
            isinstance(status, bool)
            or not isinstance(status, int)
            or not 100 <= status <= 599
        ):
            raise ValueError("Invalid recorded HTTP status")
        state["terminal"] = row
    if not exchanges:
        raise ValueError(f"Missing full transparent transport payloads: {path}")
    terminals = [
        state["terminal"]
        for state in exchanges.values()
        if state["terminal"] is not None
    ]
    responses = [
        row for row in terminals if row.get("phase", "response") == "response"
    ]
    pending = sum(state["terminal"] is None for state in exchanges.values())
    http_errors = sum((row.get("status") or 0) >= 400 for row in responses)
    known_usage = 0
    for row in responses:
        response = row.get("response")
        usage = response.get("usage") if isinstance(response, dict) else None
        if isinstance(usage, dict) and all(
            isinstance(usage.get(key), (int, float))
            and not isinstance(usage[key], bool)
            and math.isfinite(usage[key])
            and usage[key] >= 0
            for key in ("prompt_tokens", "completion_tokens")
        ):
            known_usage += 1
    return {
        "calls": len(exchanges),
        "request_events": request_events,
        "response_events": response_events,
        "error_events": error_events,
        "pending_requests": pending,
        "complete_http_responses": len(responses),
        "response_capture_complete": not pending and not error_events,
        "complete_json_responses": sum(
            isinstance(row.get("response"), dict) for row in responses
        ),
        "http_error_responses": http_errors,
        "partial_responses": sum(
            row.get("phase") == "error" and row.get("status") is not None
            for row in terminals
        ),
        "state": (
            "pending_unknown_response"
            if pending
            else "recorded_errors"
            if error_events or http_errors
            else "complete_http_capture"
        ),
        "calls_with_explicit_usage": known_usage,
        "usage_availability": (
            "complete"
            if known_usage == len(exchanges)
            else "partial"
            if known_usage
            else "unknown"
        ),
    }


def validate_transport(path) -> int:
    """Validate recorded requests, replies, and actual provider usage."""
    report = transport_summary(Path(path))
    if report["pending_requests"]:
        raise ValueError(
            "Pending transport request has unknown response and usage"
        )
    return report["calls"]
