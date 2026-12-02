"""Match conversation prefixes and retain per-episode graph and fold state.

Stateless HTTP agent harnesses resend their full message list ``H_t`` on every
turn without an explicit session cookie. ``SessionStore.resolve`` recovers the
continuity of an episode through a four-tier hierarchy:

1. Explicit episode key (``X-Self-Context-Episode`` / ``X-Session-Id``).
2. Explicit session hint (``X-Self-Context-Session``).
3. Rolling SHA-256 prefix hash match against the registered
   ``H_{t-1} + a_{t-1}`` message prefix (``strong`` match).
4. Normalized ``(model, system[:512], tools, first_user)`` fallback identity
   (``weak`` match) when a harness rewrites earlier messages in place.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import threading
import time
import uuid
from dataclasses import dataclass, field

from ..graph import Graph
from .native_history import HISTORY_SCHEMA
from .ptypes import Conversation, Mode

_TOOL_USE_SIGNATURE = "tool_use:%s:%s"
_TOOL_CALL_SIGNATURE = "%s(%s)"


def _canon_message(msg: dict) -> str:
    """A stable string for one message, ignoring fields a harness may churn."""
    role = msg.get("role", "")
    content = msg.get("content")
    if isinstance(content, list):  # Anthropic blocks, or OpenAI content parts
        parts = []
        for block in content:
            if not isinstance(block, dict):
                parts.append(str(block))
                continue
            btype = block.get("type")
            if btype == "text":
                # Canonicalize a single text block as plain text for stable
                # prefix hashes.
                parts.append(str(block.get("text", "")))
            elif btype == "tool_use":
                parts.append(
                    _TOOL_USE_SIGNATURE
                    % (
                        block.get("name", ""),
                        json.dumps(
                            block.get("input", {}),
                            sort_keys=True,
                            ensure_ascii=False,
                        ),
                    )
                )
            elif btype == "tool_result":
                inner = block.get("content")
                parts.append(
                    "tool_result:"
                    + (
                        inner
                        if isinstance(inner, str)
                        else json.dumps(
                            inner, sort_keys=True, ensure_ascii=False
                        )
                    )
                )
            else:
                parts.append(
                    json.dumps(block, sort_keys=True, ensure_ascii=False)
                )
        body = "\n".join(parts)
    else:
        body = "" if content is None else str(content)

    calls = msg.get("tool_calls") or []
    if calls:
        rendered = []
        for c in calls:
            fn = (c or {}).get("function", {}) if isinstance(c, dict) else {}
            rendered.append(
                _TOOL_CALL_SIGNATURE
                % (fn.get("name", ""), fn.get("arguments", ""))
            )
        body += "\ntool_calls:" + ";".join(rendered)
    return f"{role}\x00{body}"


def prefix_hashes(messages: list[dict]) -> list[str]:
    """Return rolling hashes for every message prefix, shortest first."""
    out, acc = [], hashlib.sha256()
    for msg in messages:
        acc = hashlib.sha256(acc.digest() + _canon_message(msg).encode("utf-8"))
        out.append(acc.hexdigest())
    return out


def weak_key(
    model: str, system: str, tool_names: list[str], first_user: str
) -> str:
    """Identity that survives a harness rewriting its own history."""
    blob = "\x00".join(
        [
            model,
            system[:512],
            ",".join(sorted(tool_names)),
            first_user[:512],
        ]
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class Session:
    """Mutable state belonging to one harness episode."""

    session_id: str
    mode: Mode
    graph: Graph
    created: float
    last_seen: float
    n_turns: int = 0
    n_ops_applied: int = 0
    n_op_errors: int = 0
    n_fallbacks: int = 0
    n_continuations: int = 0
    n_repeats_blocked: int = 0
    n_graph_shed: int = 0
    obs_count: int = 0
    # How many of the conversation's steps have already been folded into the
    # graph as
    # observation nodes. The harness re-sends the whole history every turn, so
    # without
    # this the same result would be added again on every request.
    steps_absorbed: int = 0
    namespace: str = ""
    last_errors: list = field(default_factory=list)
    # Steps the model asked to see again with `op="review"`. Held for one turn:
    # a
    # permanent pin would just be a slower way of never shedding anything.
    pinned_steps: set = field(default_factory=set)
    # self_context: interaction turns the model folded out of its
    # context
    folded: set = field(default_factory=set)
    prev_upstream: str = ""
    fold_notes: dict = field(default_factory=dict)
    last_progress_turn: int = 0
    last_checkpoint_turn: int = 0
    repeat_last: bool = False
    repeat_of: int = 0
    last_prompt_tokens: int = 0
    last_request_chars: int = (
        0  # size of the request last_prompt_tokens was counted on
    )
    last_graph_change_turn: int = 0
    n_window_sheds: int = 0
    long_nodes: list = field(
        default_factory=list
    )  # nodes written over NODE_MAX
    verified: bool = False  # pre-submit check done
    out_tokens: int = 0  # output tokens of all upstream calls
    n_verify: int = 0
    last_n_shed: int = (
        0  # measurement only: previous upstream request, for prefix reuse
    )
    full_per_char: float = 0.0  # tokens/char of the last request sent unshed
    in_flight: int = 0  # self_context requests running on this session
    # sla baseline: the harness-owned research state (see sla-
    # baseline/sla_adapter.py)
    sla_plan: dict | None = None
    sla_epoch_turn_idx: int = 0
    sla_epoch_trials: int = 0
    sla_regimes: dict = field(default_factory=dict)
    n_advisor_calls: int = 0
    # What the context model wrote each turn, keyed by the stripped text the
    # harness stored. The harness never sees the <graph> block; the model must,
    # or it
    # reads its own history as "replies have no graph block" and stops writing
    # one.
    originals: dict = field(default_factory=dict)
    n_reviews: int = 0
    conversation: Conversation | None = None
    # The in-memory turn record serves /self_context/sessions/{id}.
    # Its durable copy is the JSONL written by record.py.
    trace: list[dict] = field(default_factory=list)


class SessionStore:
    """Prefix-hash -> session, with a weak-key fallback and LRU eviction."""

    def __init__(
        self, max_sessions: int = 2000, ttl_seconds: float = 6 * 3600
    ) -> None:
        """Configure session capacity and idle expiry."""
        self._lock = threading.Lock()
        self._sessions: dict[str, Session] = {}
        self._by_prefix: dict[str, str] = {}
        self._by_weak: dict[str, str] = {}
        self._prefixes_of: dict[str, list[str]] = {}
        self.max_sessions = max_sessions
        self.ttl = ttl_seconds
        self.stats = {"strong": 0, "weak": 0, "cold": 0}

    # ------------------------------------------------------------------ lookup

    @staticmethod
    def _ns(mode: Mode, episode: str | None) -> str:
        """Hash namespace."""
        return f"{mode}|{episode or ""}|"

    def resolve(
        self,
        messages: list[dict],
        mode: Mode,
        model: str,
        system: str,
        tool_names: list[str],
        hint: str | None = None,
        episode: str | None = None,
    ) -> tuple[Session, str]:
        """Find the session this request continues, or open a new one."""
        first_user = ""
        for m in messages:
            if m.get("role") == "user":
                first_user = _canon_message(m)
                break
        ns = self._ns(mode, episode)
        wkey = ns + weak_key(model, system, tool_names, first_user)

        k = sum(1 for m in messages if m.get("role") == "assistant")

        with self._lock:
            self._evict_locked()

            if hint and hint in self._sessions:
                sess = self._sessions[hint]
                sess.last_seen = time.time()
                self.stats["strong"] += 1
                return sess, "strong"

            if k == 0:
                sess = self._open_locked(mode)
                sess.namespace = ns
                self._by_weak[wkey] = sess.session_id
                self.stats["cold"] += 1
                return sess, "cold"

            hashes = prefix_hashes(messages)
            for h in reversed(hashes):  # longest known prefix wins
                sid = self._by_prefix.get(ns + h)
                if sid and sid in self._sessions:
                    sess = self._sessions[sid]
                    sess.last_seen = time.time()
                    self.stats["strong"] += 1
                    return sess, "strong"

            sid = self._by_weak.get(wkey)
            # Weak matches must have the same turn count as this request.
            if (
                sid
                and sid in self._sessions
                and self._sessions[sid].mode == mode
                and self._sessions[sid].n_turns in (k, k + 1)
            ):
                sess = self._sessions[sid]
                sess.last_seen = time.time()
                self.stats["weak"] += 1
                return sess, "weak"

            sess = self._open_locked(mode)
            sess.namespace = ns
            self._by_weak[wkey] = sess.session_id
            self.stats["cold"] += 1
            return sess, "cold"

    def register(
        self, session: Session, messages: list[dict], assistant_message: dict
    ) -> None:
        """Register the conversation position for the next prefix match."""
        with self._lock:
            keys = prefix_hashes(messages + [assistant_message])
            owned = self._prefixes_of.setdefault(session.session_id, [])
            for h in keys[-2:]:
                self._by_prefix[session.namespace + h] = session.session_id
                owned.append(session.namespace + h)

    def snapshot(self, path: str) -> int:
        """Atomically snapshot sessions, omitting rebuilt per-turn fields."""
        with self._lock:
            sess = {}
            for sid, s0 in self._sessions.items():
                s1 = copy.copy(s0)
                s1.conversation, s1.prev_upstream, s1.trace = None, "", []
                s1.in_flight = 0  # a restored request is no longer running
                sess[sid] = s1
            blob = pickle.dumps(
                {
                    "history_schema": HISTORY_SCHEMA,
                    "sessions": sess,
                    "by_prefix": dict(self._by_prefix),
                    "by_weak": dict(self._by_weak),
                    "prefixes_of": {
                        k: list(v) for k, v in self._prefixes_of.items()
                    },
                    "stats": dict(self.stats),
                },
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "wb") as fh:
            fh.write(blob)
        os.replace(tmp, path)
        return len(sess)

    def restore(self, path: str) -> int:
        """Restore a local session snapshot and rebuild eviction bookkeeping."""
        if not os.path.exists(path):
            return 0
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        if d.get("history_schema") != HISTORY_SCHEMA:
            raise ValueError(
                "Incompatible history runtime/schema in checkpoint"
            )
        with self._lock:
            self._sessions.update(d.get("sessions") or {})
            self._by_prefix.update(d.get("by_prefix") or {})
            self._by_weak.update(d.get("by_weak") or {})
            for k, v in (d.get("prefixes_of") or {}).items():
                self._prefixes_of.setdefault(k, []).extend(v)
            for s in (d.get("sessions") or {}).values():
                s.in_flight = 0
            self._evict_locked()
            return len(self._sessions)

    # ------------------------------------------------------------- maintenance

    def _open_locked(self, mode: Mode) -> Session:
        sid = "tfs_" + uuid.uuid4().hex[:16]
        now = time.time()
        sess = Session(
            session_id=sid, mode=mode, graph=Graph(), created=now, last_seen=now
        )
        self._sessions[sid] = sess
        return sess

    # Pin active self_context sessions against eviction and refresh last_seen on
    # completion.
    def begin(self, session: Session) -> None:
        """Pin a session while its native request is in flight."""
        with self._lock:
            session.in_flight = getattr(session, "in_flight", 0) + 1

    def end(self, session: Session) -> None:
        """Release a request pin and refresh the session activity timestamp."""
        with self._lock:
            session.in_flight = max(0, getattr(session, "in_flight", 0) - 1)
            session.last_seen = time.time()

    def _evict_locked(self) -> None:
        now = time.time()
        stale = [
            sid
            for sid, s in self._sessions.items()
            if now - s.last_seen > self.ttl and not getattr(s, "in_flight", 0)
        ]
        overflow = max(0, len(self._sessions) - self.max_sessions)
        if overflow:
            by_age = sorted(
                (
                    (sid, s)
                    for sid, s in self._sessions.items()
                    if not getattr(s, "in_flight", 0)
                ),
                key=lambda kv: kv[1].last_seen,
            )
            stale += [sid for sid, _ in by_age[:overflow]]
        for sid in set(stale):
            self._sessions.pop(sid, None)
            for h in self._prefixes_of.pop(sid, []):
                self._by_prefix.pop(h, None)
            for k, v in list(self._by_weak.items()):
                if v == sid:
                    self._by_weak.pop(k, None)

    # ------------------------------------------------------------------ views

    def get(self, session_id: str) -> Session | None:
        """Find an active session by its stable identifier."""
        return self._sessions.get(session_id)

    def active_sessions(self) -> list[Session]:
        """Return a locked snapshot of retained sessions."""
        with self._lock:
            return list(self._sessions.values())

    def summary(self) -> dict:
        """Return match counters and compact retained-session details."""
        total = sum(self.stats.values()) or 1
        with self._lock:
            return {
                "n_sessions": len(self._sessions),
                "matches": dict(self.stats),
                # The number to watch. Weak matches are guesses and cold starts
                # mean
                # the graph began empty on a turn that was not turn one.
                "strong_match_rate": self.stats["strong"] / total,
                "weak_match_rate": self.stats["weak"] / total,
            }
