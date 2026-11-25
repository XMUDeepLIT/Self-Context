"""Turn record: extracted engine implementation."""

from __future__ import annotations

import gzip
import json
import re
import threading
import time

from . import PROXY_VERSION
from .adapters import assistant_message_for_hash
from .ptypes import ProxyRequest, TurnResult
from .record import Recorder
from .session import Session, SessionStore
from .settings import current_settings
from .turn_helpers import _LOGGER


def _trace_text(m: dict) -> str:
    """Render message text and calls, retaining long heads and tails."""
    c = m.get("content")
    if not isinstance(c, str):
        c = json.dumps(c, ensure_ascii=False) if c else ""
    if m.get("tool_calls"):
        c += ("\n" if c else "") + json.dumps(
            m["tool_calls"], ensure_ascii=False
        )
    return c if len(c) <= 8000 else c[:3000] + "\n[...]\n" + c[-5000:]


def _version() -> str:

    return PROXY_VERSION


def _finish(
    req: ProxyRequest,
    store: SessionStore,
    session: Session,
    recorder: Recorder,
    result: TurnResult,
    t0: float,
    assistant_override: dict | None = None,
) -> None:
    # The assistant turn is registered exactly as the harness will store it. For
    # verbatim passthrough that is the upstream message itself, raw argument
    # strings
    # and all; re-serialising it would hash differently from what comes back.
    store.register(
        session,
        req.messages,
        assistant_override
        or assistant_message_for_hash(result.commit, req.wire),
    )

    row = {
        "proxy_version": PROXY_VERSION,
        "ts": time.time(),
        "latency_s": round(time.time() - t0, 3),
        "wire": req.wire,
        "mode": result.mode,
        "model": req.model,
        "session_id": result.session_id,
        "session_match": result.session_match,
        "turn": session.n_turns,
        "n_messages_in": len(req.messages),
        "n_tools": len(req.tools),
        "n_steps": len(session.conversation.steps)
        if session.conversation
        else 0,
        "n_dropped": result.n_dropped,
        "n_reviewed": result.n_reviewed,
        "harness_format_lines_removed": result.n_format_removed,
        "harness_format_removed_text": [x[:80] for x in result.format_removed],
        "n_reviews_requested": len(session.pinned_steps),
        "n_ops": result.n_ops,
        # Count any graph block as protocol engagement, including empty blocks.
        "protocol_engaged": (
            "<graph" in (result.reply.text or "")
            or "<graph" in (result.reply.reasoning or "")
            or "<operations" in (result.reply.text or "")
        ),
        "op_errors": result.op_errors,
        "graph": result.graph_stats,
        "fell_back": result.fell_back,
        "body_edits": getattr(result, "body_edits", []),
        "delivery_retries": getattr(result, "delivery", []),  # delivery guard
        "fallback_reason": result.fallback_reason,
        "salvaged": getattr(result, "salvaged", False),
        # Count delivered action tokens separately from graph-operation tokens.
        "commit_chars": len(result.commit.text or ""),
        "reply_chars": len(result.reply.text or ""),
        "finish_reason": result.reply.finish_reason,
        "discarded_reply": result.discarded_reply[:4000],
        "discarded_finish": result.discarded_finish,
        # Track reasoning output separately from protocol text found only in
        # reasoning.
        "reasoning_present": bool(result.reply.reasoning),
        "reasoning_leak": bool(
            re.search(
                r"<(graph|operations|commit)\b", result.reply.reasoning or ""
            )
        )
        and not re.search(
            r"<(graph|operations|commit)\b", result.reply.text or ""
        ),
        "prompt_tokens": result.reply.prompt_tokens,
        "upstream_calls": len(result.upstream_raws or []),
        "n_verify": session.n_verify,  # pre-submit checks so far
        "n_repeats_blocked": session.n_repeats_blocked,
        "prefix_reuse_chars": (
            getattr(result, "prefix_reuse", None) or (None, None)
        )[0],
        "request_chars": (
            getattr(result, "prefix_reuse", None) or (None, None)
        )[1],
        "completion_tokens": result.reply.completion_tokens,
        "commit": result.commit.text[:2000],
        "tool_name": ",".join(n for n, _ in result.commit.all_calls) or None,
        "upstream_reply": result.reply.text[:4000],
        "rewritten": [
            {"role": m.get("role"), "content": _trace_text(m)}
            for m in (result.rewritten_messages or [])
        ],
    }
    session.trace.append(
        {
            k: row[k]
            for k in (
                "turn",
                "n_ops",
                "n_dropped",
                "fell_back",
                "commit",
                "tool_name",
                "session_match",
            )
        }
    )
    recorder.turn(row)
    _full_record(req, session, result, row)


_FULL_LOCK = threading.Lock()


def _full_record(
    req: ProxyRequest, session: Session, result: TurnResult, row: dict
) -> None:
    """Append request deltas, upstream exchanges, and graph state."""
    path = current_settings().runtime.full_trace_path
    if not path:
        return
    try:
        n0 = getattr(session, "_full_n_in", 0)
        msgs = list(req.messages or [])
        g = getattr(session, "graph", None)
        nodes = None
        if g is not None and getattr(g, "nodes", None) is not None:
            nodes = {
                nid: {
                    "type": n.type,
                    "parents": list(n.parents),
                    "content": n.content,
                    "status": n.status,
                    "removed": n.removed,
                    "v": n.v,
                    "attrs": dict(n.attrs),
                }
                for nid, n in g.nodes.items()
            }
        rec = {
            "ts": row.get("ts"),
            "session_id": row.get("session_id"),
            "turn": row.get("turn"),
            "mode": row.get("mode"),
            "model": row.get("model"),
            "n_messages_in": len(msgs),
            "request_in_new": msgs[n0:] if n0 <= len(msgs) else msgs,
            "upstream_bodies": getattr(result, "upstream_bodies", None),
            "upstream_raws": getattr(result, "upstream_raws", None),
            "commit": result.commit.text if result.commit else None,
            "commit_calls": [
                list(c)
                for c in (result.commit.all_calls if result.commit else [])
            ],
            "n_ops": result.n_ops,
            "op_errors": result.op_errors,
            "graph_stats": result.graph_stats,
            "graph_nodes": nodes,
            "folded": sorted(getattr(session, "folded", set()) or []),
        }
        line = (json.dumps(rec, ensure_ascii=False, default=str) + "\n").encode(
            "utf-8"
        )
        with _FULL_LOCK, gzip.open(path, "ab") as fh:
            fh.write(line)
        # Keep the existing snapshot field for restored evaluation sessions.
        session._full_n_in = len(msgs)  # pylint: disable=protected-access
    # Optional counting, discovery, and trace failures retain their fallback.
    # pylint: disable-next=broad-exception-caught
    except Exception as exc:  # noqa: BLE001 - optional counting/trace fallback
        _LOGGER.debug("Full trace could not be written", exc_info=True)
        try:
            print(f"full trace write failed: {exc!r}", flush=True)
        # Optional counting, discovery, and trace failures retain their
        # fallback.
        # pylint: disable-next=broad-exception-caught
        except Exception:  # noqa: BLE001 - optional counting/trace fallback
            _LOGGER.debug("Full trace diagnostic failed", exc_info=True)
