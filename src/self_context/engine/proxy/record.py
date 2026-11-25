"""Record per-turn traces and aggregate proxy counters."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TextIO

_LOGGER = logging.getLogger(__name__)


class Recorder:
    """Thread-safe JSONL turn recorder with aggregate usage counters."""

    def __init__(self, path: str | None = None) -> None:
        """Select the trace destination and initialize counters."""
        self.path = path or os.environ.get(
            "SELF_CONTEXT_TRACE", "logs/proxy_trace.jsonl"
        )
        self._lock = threading.Lock()
        self.counts: Counter = Counter()
        self.t0 = time.time()

    @contextmanager
    def _open(self) -> Iterator[TextIO]:
        """Own the append handle for one complete journal write."""
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as trace_file:
            yield trace_file

    def turn(self, row: dict) -> None:
        """Record a turn without allowing trace failures to stop inference."""
        with self._lock:
            c = self.counts
            c["turns"] += 1
            c["match_" + row.get("session_match", "cold")] += 1
            c["mode_" + row.get("mode", "?")] += 1
            if row.get("fell_back"):
                c["fallbacks"] += 1
            if row.get("salvaged"):
                c["salvaged"] += 1
            if row.get("mode", "").startswith("self_context") and not row.get(
                "n_ops"
            ):
                c["ops_missing"] += 1
            if row.get("reasoning_leak"):
                c["reasoning_leak"] += 1
            if row.get("reasoning_present"):
                c["reasoning_present"] += 1
            c["op_errors"] += len(row.get("op_errors") or [])
            c["prompt_tokens"] += int(row.get("prompt_tokens") or 0)
            c["completion_tokens"] += int(row.get("completion_tokens") or 0)
            try:
                with self._open() as trace_file:
                    trace_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    trace_file.flush()
            # Trace I/O must never replace a completed model result with an
            # error.
            # pylint: disable-next=broad-exception-caught
            except Exception:
                _LOGGER.debug(
                    "Proxy turn trace could not be written", exc_info=True
                )

    def stats(self) -> dict:
        """Return usage totals, match rates, and elapsed recording time."""
        with self._lock:
            c = self.counts
            turns = max(1, c["turns"])
            # Native turns historically use a denominator of one here; retain
            # that accounting behavior after removing the retired XML modes.
            tf = 1
            return {
                "uptime_s": round(time.time() - self.t0, 1),
                "turns": c["turns"],
                "by_mode": {
                    k[5:]: v for k, v in c.items() if k.startswith("mode_")
                },
                "session_match": {
                    k[6:]: v for k, v in c.items() if k.startswith("match_")
                },
                "strong_match_rate": c["match_strong"] / turns,
                "ops_missing_rate": c["ops_missing"] / tf,
                "fallback_rate": c["fallbacks"] / turns,
                # Replies in the harness's own format, used as-is. Not a
                # failure, but
                # a high rate means the protocol's format instruction is being
                # ignored.
                "salvage_rate": c["salvaged"] / turns,
                "op_errors_per_turn": c["op_errors"] / turns,
                "reasoning_present": c["reasoning_present"],
                # protocol found only in reasoning_content: the method silently
                # off
                "reasoning_leak": c["reasoning_leak"],
                "prompt_tokens": c["prompt_tokens"],
                "completion_tokens": c["completion_tokens"],
                "trace": self.path,
            }
