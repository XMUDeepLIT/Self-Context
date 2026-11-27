"""Opt-in BCP attempt observation, independent of parsing and retry policy."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Protocol

import httpx

from self_context.providers.full_journal import (
    REQUEST_CONTEXT,
    FullJournal,
    _exception_fields,
    body_fields,
)
from self_context.providers.trace import RecordingTransport, WireTrace
from self_context.traces import read_jsonl


class EpisodeObserver(Protocol):
    """Consume an isolated full event; exceptions must not be ignored."""

    def __call__(self, event: dict) -> None:
        """Observe actions, results, errors, or actual final harness history."""
        ...


class RecordingFailure(BaseException):
    """Abort recording failures instead of grading missing evidence."""


def observe(observer: EpisodeObserver | None, event: dict) -> None:
    """Deliver detached data that cannot alter the harness."""
    if observer is not None:
        try:
            observer(
                deepcopy({"context": dict(REQUEST_CONTEXT.get()), **event})
            )
        except Exception as exc:
            raise RecordingFailure("BCP full recording failed") from exc


class ReactJournal:
    """Own fresh archives and optionally forward final-history events."""

    def __init__(
        self,
        directory: str | Path,
        *,
        on_final: Callable[[dict], None] | None = None,
    ) -> None:
        """Refuse existing destinations, including stopped or active runs."""
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        self.events = FullJournal(self.directory / "react.full.jsonl.gz")
        self.episodes = FullJournal(self.directory / "episodes.full.jsonl.gz")
        self.wire = _StrictWireTrace(self.directory / "http")
        self.on_final = on_final

    def __call__(self, event: dict) -> None:
        """Archive full event bytes, integrity fields, and structured data."""
        # The integrity fields cover this exact full JSON event, not a preview.
        payload = json.dumps(event, ensure_ascii=False, allow_nan=False).encode(
            "utf-8"
        )
        journal = (
            self.episodes
            if event["event"] == "episode_attempt_end"
            else self.events
        )
        journal.write({**event, **body_fields(payload)})
        if (
            event["event"] == "episode_attempt_end"
            and self.on_final is not None
        ):
            self.on_final(deepcopy(event))

    def transport(
        self, inner: httpx.AsyncBaseTransport | None = None
    ) -> RecordingTransport:
        """Compose per-client transport without patching HTTPX globals."""
        return RecordingTransport(
            inner or httpx.AsyncHTTPTransport(retries=0), self.wire, "bcp_proxy"
        )


class _StrictWireTrace(WireTrace):
    """Ensure archive failures cannot be mistaken for retriable HTTP errors."""

    def event(self, **fields) -> None:
        try:
            super().event(**fields)
        except Exception as exc:
            raise RecordingFailure("BCP wire journal failed") from exc

    def write(self, filename: str, **fields) -> None:
        try:
            super().write(filename, **fields)
        except Exception as exc:
            raise RecordingFailure("BCP wire journal failed") from exc


async def observed_tool_step(
    env,
    action: str,
    observer: EpisodeObserver,
    append_result: Callable[[str], None],
    tool_call_id: str | None = None,
) -> str:
    """Drain an already started local tool on cancellation before final history.

    Cancellation must not lose a result from an unkillable executor thread.
    This opt-in recording boundary waits for that one invocation, never reruns
    it, appends its result, then propagates cancellation. Legacy calls bypass
    this boundary.
    """
    fields = {"action": action, "tool_call_id": tool_call_id}
    observe(observer, {"event": "tool_action", **fields})
    task = asyncio.create_task(asyncio.to_thread(env.step, action))
    cancelled = None
    try:
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
            result = await task
    except BaseException as exc:
        observe(
            observer,
            {"event": "tool_error", **fields, **_exception_fields(exc)},
        )
        raise
    append_result(result)
    observe(
        observer,
        {
            "event": "tool_result",
            **fields,
            "observation": result,
            "tool_calls": env.n_calls,
            "done": env.done,
        },
    )
    if cancelled is not None:
        raise cancelled
    return result


def validate_client_recording(directory: str | Path) -> dict:
    """Check byte integrity and attempt termination without running tools."""
    directory = Path(directory)
    files = [
        directory / "react.full.jsonl.gz",
        directory / "episodes.full.jsonl.gz",
        directory / "http/upstream.full.jsonl",
    ]
    rows = []
    errors = []
    for path in files:
        if not path.is_file():
            errors.append(f"Missing {path.name}")
            continue
        for event in read_jsonl(path):
            kind = event.get("event", "")
            if kind in {"http_exception", "http_request_error"}:
                if event.get("complete") is not False or not event.get(
                    "exception_type"
                ):
                    errors.append(
                        f"Malformed bodyless HTTP failure in {path.name}"
                    )
                rows.append(event)
                continue
            raw = event.get("body_utf8")
            body = (
                raw.encode("utf-8")
                if isinstance(raw, str)
                else base64.b64decode(
                    event.get("body_base64", ""), validate=True
                )
            )
            if len(body) != event.get("body_bytes") or hashlib.sha256(
                body
            ).hexdigest() != event.get("body_sha256"):
                errors.append(f"Body integrity mismatch in {path.name}")
            if kind.startswith(("episode_", "tool_", "client_", "no_action")):
                payload = json.loads(body)
                if any(
                    event.get(key) != value for key, value in payload.items()
                ):
                    errors.append(f"Structured/payload mismatch in {path.name}")
            rows.append(event)

    def attempt(event):
        ctx = event.get("context") or {}
        return (ctx.get("model"), ctx.get("task_id"), ctx.get("attempt"))

    starts = [
        attempt(e) for e in rows if e.get("event") == "episode_attempt_start"
    ]
    ends = [attempt(e) for e in rows if e.get("event") == "episode_attempt_end"]
    if (
        not starts
        or sorted(map(str, starts)) != sorted(map(str, ends))
        or len(ends) != len(set(ends))
    ):
        errors.append(
            "Missing, unmatched, or duplicate final attempt histories"
        )
    for e in rows:
        if e.get("event") == "episode_attempt_end" and (
            not e.get("history_observed")
            or not isinstance(e.get("harness_messages"), list)
        ):
            errors.append("Final harness history not observed")
    finals = {
        attempt(e): e for e in rows if e.get("event") == "episode_attempt_end"
    }
    for key, final in finals.items():
        expected = [
            (e.get("tool_call_id"), e.get("observation"))
            for e in rows
            if e.get("event") in {"tool_result", "no_action"}
            and attempt(e) == key
        ]
        actual = [
            (m.get("tool_call_id"), m.get("content"))
            if m.get("role") == "tool"
            else (None, m["content"][len("Observation: ") :])
            for m in final.get("harness_messages", [])
            if m.get("role") == "tool"
            or (
                m.get("role") == "user"
                and isinstance(m.get("content"), str)
                and m["content"].startswith("Observation: ")
            )
        ]
        # Compare occurrences in order, including native IDs and synthetic
        # no-action observations. Repeated text cannot stand in for a later
        # missing result, and unexpected extra results are not accepted either.
        if actual != expected:
            errors.append(
                "Ordered tool results missing from final harness history"
            )
    requests = {
        e["exchange_id"] for e in rows if e.get("event") == "http_request"
    }
    terminals = {
        e["exchange_id"]
        for e in rows
        if e.get("event") in {"http_response", "http_exception"}
    }
    read_errors = [e for e in rows if e.get("event") == "http_request_error"]
    if requests != terminals or not (requests or read_errors):
        errors.append("Pending or unmatched HTTP exchanges")
    return {
        "status": "FAIL" if errors else "PASS",
        "errors": errors,
        "attempts": len(ends),
        "http_attempts": len(requests),
        "http_request_read_errors": len(read_errors),
        "incomplete_http_responses": sum(
            e.get("event") == "http_response" and not e.get("complete")
            for e in rows
        ),
        "failed_episode_attempts": sum(
            e.get("event") == "episode_attempt_end"
            and e.get("error") is not None
            for e in rows
        ),
        "scope": (
            "BCP client observed history and HTTP only; "
            "not judge or task accuracy"
        ),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Read-only BCP client recording validation"
    )
    parser.add_argument("--check", type=Path, required=True)
    options = parser.parse_args()
    report = validate_client_recording(options.check)
    print(json.dumps(report, indent=2))
    raise SystemExit(report["status"] != "PASS")
