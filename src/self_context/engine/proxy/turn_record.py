"""Turn completion registration, JSONL diagnostics, and gzipped full traces.

At the end of every proxy turn (`finalize_turn`), the proxy:
1. Registers the exact harness-visible assistant message in `SessionStore` so
   the next turn's message-prefix hash matches without drift.
2. Appends a compact JSONL diagnostic row via `Recorder.turn(...)`.
3. Optionally writes lossless request deltas, upstream payloads, and full graph
   node state to a `.jsonl.gz` archive (`write_full_trace`).
"""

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
from .turn_helpers import PROXY_LOGGER


def _trace_text(message: dict) -> str:
    """Render message text and tool calls, truncating only the middle."""
    content = message.get("content")
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False) if content else ""
    if message.get("tool_calls"):
        content += ("\n" if content else "") + json.dumps(
            message["tool_calls"], ensure_ascii=False
        )
    if len(content) <= 8000:
        return content
    return content[:3000] + "\n[...]\n" + content[-5000:]


def proxy_version() -> str:
    """Return the protocol trace schema version."""
    return PROXY_VERSION


def finalize_turn(
    req: ProxyRequest,
    store: SessionStore,
    session: Session,
    recorder: Recorder,
    result: TurnResult,
    t0: float,
    assistant_override: dict | None = None,
) -> None:
    """Register session prefix state and persist turn-level diagnostics."""
    # Register the assistant turn exactly as the harness will store it so
    # next-turn prefix hashing matches verbatim.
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
        "delivery_retries": getattr(result, "delivery", []),
        "fallback_reason": result.fallback_reason,
        "salvaged": getattr(result, "salvaged", False),
        "commit_chars": len(result.commit.text or ""),
        "reply_chars": len(result.reply.text or ""),
        "finish_reason": result.reply.finish_reason,
        "discarded_reply": result.discarded_reply[:4000],
        "discarded_finish": result.discarded_finish,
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
        "n_verify": session.n_verify,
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
            {"role": msg.get("role"), "content": _trace_text(msg)}
            for msg in (result.rewritten_messages or [])
        ],
    }
    session.trace.append(
        {
            key: row[key]
            for key in (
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
    write_full_trace(req, session, result, row)


_FULL_LOCK = threading.Lock()


def write_full_trace(
    req: ProxyRequest, session: Session, result: TurnResult, row: dict
) -> None:
    """Append request deltas, upstream payloads, and full graph nodes."""
    path = current_settings().runtime.full_trace_path
    if not path:
        return
    try:
        prev_count = getattr(session, "_full_n_in", 0)
        messages = list(req.messages or [])
        graph = getattr(session, "graph", None)
        nodes = None
        if graph is not None and getattr(graph, "nodes", None) is not None:
            nodes = {
                node_id: {
                    "type": node.type,
                    "parents": list(node.parents),
                    "content": node.content,
                    "status": node.status,
                    "removed": node.removed,
                    "v": node.v,
                    "attrs": dict(node.attrs),
                }
                for node_id, node in graph.nodes.items()
            }
        record = {
            "ts": row.get("ts"),
            "session_id": row.get("session_id"),
            "turn": row.get("turn"),
            "mode": row.get("mode"),
            "model": row.get("model"),
            "n_messages_in": len(messages),
            "request_in_new": (
                messages[prev_count:]
                if prev_count <= len(messages)
                else messages
            ),
            "upstream_bodies": getattr(result, "upstream_bodies", None),
            "upstream_raws": getattr(result, "upstream_raws", None),
            "commit": result.commit.text if result.commit else None,
            "commit_calls": [
                list(call)
                for call in (result.commit.all_calls if result.commit else [])
            ],
            "n_ops": result.n_ops,
            "op_errors": result.op_errors,
            "graph_stats": result.graph_stats,
            "graph_nodes": nodes,
            "folded": sorted(getattr(session, "folded", set()) or []),
        }
        line = (
            json.dumps(record, ensure_ascii=False, default=str) + "\n"
        ).encode("utf-8")
        with _FULL_LOCK, gzip.open(path, "ab") as handle:
            handle.write(line)
        # Keep the existing snapshot field for restored evaluation sessions.
        session._full_n_in = len(messages)  # pylint: disable=protected-access
    # Optional counting, discovery, and trace failures retain their fallback.
    # pylint: disable-next=broad-exception-caught
    except Exception as exc:  # noqa: BLE001
        PROXY_LOGGER.debug("Full trace could not be written", exc_info=True)
        try:
            print(f"full trace write failed: {exc!r}", flush=True)
        # pylint: disable-next=broad-exception-caught
        except Exception:  # noqa: BLE001
            PROXY_LOGGER.debug("Full trace diagnostic failed", exc_info=True)


# Retained aliases for internal/test compatibility.
# pylint: disable=invalid-name
_version = proxy_version
_finish = finalize_turn
_full_record = write_full_trace
# pylint: enable=invalid-name
