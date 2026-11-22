"""Check that an exported proxy trace contains full upstream payloads."""

import gzip
import json
from pathlib import Path


def read_jsonl(path: Path):
    """Yield decoded records from a plain or gzip-compressed JSONL file."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Malformed JSON at {path.name}:{number}"
                ) from error


def _usage(raw):
    """Reported nonnegative counters plus whether this call's usage is final.

    Do not infer tokens from text, total_tokens, legacy summary defaults or an
    unreported/failed stream. Known partial counters remain useful as subtotals.
    """
    if not isinstance(raw, dict):
        return None, None, False
    usage = raw.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    unknown = raw.get("unknown_usage_fields") or []

    def counter(field):
        """Read a reported count, preserving unknown usage as missing."""
        value = usage.get(field)
        if raw.get("usage_reporting") == "unknown" or field in unknown:
            return None
        return (
            value
            if isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 0
            else None
        )

    prompt, completion = counter("prompt_tokens"), counter("completion_tokens")
    complete = prompt is not None and completion is not None
    if (
        raw.get("usage_complete") is False
        or raw.get("error")
        or raw.get("error_events")
    ):
        complete = False
    if raw.get("record_kind") == "captured-openai-sse":
        # A counter seen before an interrupted stream ends is an observed
        # subtotal, not a proven final bill. Preserve it without declaring zero
        # or complete usage for the missing remainder.
        complete = (
            complete
            and raw.get("provider_eof") is True
            and raw.get("done_observed") is True
        )
    return prompt, completion, complete


def check_full_trace(path: Path) -> dict:
    """Validate payload presence, without inferring missing observations."""
    turns = calls = known_prompt_tokens = known_completion_tokens = (
        unknown_calls
    ) = 0
    sessions = set()
    errors = []
    for row in read_jsonl(path):
        turns += 1
        session = row.get("session_id")
        sessions.add(session)
        required = {
            "request_in_new",
            "upstream_bodies",
            "upstream_raws",
            "commit",
            "commit_calls",
            "graph_nodes",
            "folded",
        }
        missing = sorted(required - row.keys())
        if missing:
            errors.append({"record": turns, "missing_fields": missing})
        bodies = row.get("upstream_bodies") or []
        raws = row.get("upstream_raws") or []
        if not bodies or len(bodies) != len(raws):
            errors.append(
                {
                    "record": turns,
                    "error": "Upstream request/response count mismatch",
                }
            )
        for body in bodies:
            if not isinstance(body, dict) or not isinstance(
                body.get("messages"), list
            ):
                errors.append(
                    {
                        "record": turns,
                        "error": "Missing actual upstream messages",
                    }
                )
        # A request with no captured reply is still an attempted physical call;
        # its missing usage cannot disappear from the aggregate denominator.
        for index in range(max(len(bodies), len(raws))):
            calls += 1
            raw = raws[index] if index < len(raws) else None
            prompt, completion, complete = _usage(raw)
            unknown_calls += not complete
            if prompt is not None:
                known_prompt_tokens += prompt
            if completion is not None:
                known_completion_tokens += completion
            if not isinstance(raw, dict) or not raw.get("choices"):
                errors.append(
                    {"record": turns, "error": "Missing raw upstream choices"}
                )
    if not turns:
        errors.append({"error": "Empty trace"})
    return {
        "status": "PASS" if not errors else "FAIL",
        "turns": turns,
        "sessions": len(sessions),
        "upstream_calls": calls,
        "prompt_tokens": known_prompt_tokens if unknown_calls == 0 else None,
        "completion_tokens": (
            known_completion_tokens if unknown_calls == 0 else None
        ),
        "usage_complete": unknown_calls == 0,
        "usage_unknown_calls": unknown_calls,
        "known_prompt_tokens": known_prompt_tokens,
        "known_completion_tokens": known_completion_tokens,
        "errors": errors,
        "scope": (
            "Recorded payload schema and call accounting, not task correctness"
        ),
    }
