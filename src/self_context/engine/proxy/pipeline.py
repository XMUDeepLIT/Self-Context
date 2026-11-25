"""Dispatch context-management turns and expose shared pipeline entry points."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from .adapters import (
    commit_from_upstream_calls,
    conversation_from,
    openai_messages_for_passthrough,
)
from .delivery import _guard_on, guarded_chat
from .native_turn import _native_turn
from .openai_turn import passthrough_openai
from .ptypes import ProxyRequest, TurnResult, UpstreamReply
from .record import Recorder
from .session import SessionStore
from .sla_turn import _sla_turn
from .turn_helpers import OPS_TOKEN_ALLOWANCE, _account_all_calls, ctx_room
from .turn_record import _finish, _full_record
from .upstream import ChatClient, UpstreamError
from .xml_turn import xml_turn

__all__ = ["_full_record", "passthrough_openai", "run_turn"]


@dataclass
class _TurnUpstream:
    """A request-owned chat callable that records that turn's exchanges."""

    chat: Callable[..., Awaitable[UpstreamReply]]


async def run_turn(
    req: ProxyRequest,
    store: SessionStore,
    upstream: ChatClient,
    recorder: Recorder,
    budget: int,
) -> TurnResult:
    """Run one harness turn under the active request-local context policy."""
    t0 = time.time()
    bodies, raws = [], []
    original_chat = upstream.chat

    harness_budgets = {
        req.max_tokens,
        (req.max_tokens or 0) + OPS_TOKEN_ALLOWANCE,
    } - {
        0,
        None,
    }

    async def chat(*a, **kw):  # record every upstream exchange for the trace
        # Delivery guard: the harness's own budget (not internal fixed ones,
        # e.g. SLA's
        # advisor) becomes a large upstream budget; if the window cannot hold
        # it, the room
        # the server reports is used instead (never less than what the harness
        # asked for).
        want = kw.get("max_tokens")
        if _guard_on() and want in harness_budgets:
            kw["max_tokens"] = (
                None  # upstream unlimited; the cap is applied on delivery
            )
        try:
            r = await original_chat(*a, **kw)
        except UpstreamError as exc:
            room = ctx_room(str(exc))
            if not (
                room is not None
                and want
                and (kw.get("max_tokens") or 1 << 30) > want
            ):
                raise
            kw["max_tokens"] = max(want, room)
            r = await original_chat(*a, **kw)
        bodies.append(getattr(r, "request_body", None))
        raws.append(getattr(r, "raw", None) or {"text": r.text})
        return r

    upstream = _TurnUpstream(chat)
    tool_names = [t.name for t in req.tools]
    session, match = store.resolve(
        req.messages,
        req.mode,
        req.model,
        req.system,
        tool_names,
        hint=req.session_key_hint,
        episode=req.episode_key,
    )
    session.n_turns += 1
    conv = conversation_from(req)
    session.conversation = conv

    # ------------------------------------------------------------- passthrough
    if req.mode == "passthrough":
        reply, probs = await guarded_chat(
            upstream,
            openai_messages_for_passthrough(req),
            req,
            model=None,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            stop=req.stop,
            tools=req.oai_tools or None,
            tool_choice=req.tool_choice,
        )
        commit = commit_from_upstream_calls(reply)
        result = TurnResult(
            commit=commit,
            reply=reply,
            mode=req.mode,
            session_id=session.session_id,
            session_match=match,
            n_ops=0,
        )
        result.delivery = probs
        if probs:
            _account_all_calls(reply, None, raws)
        result.upstream_bodies, result.upstream_raws = bodies, raws
        _finish(req, store, session, recorder, result, t0)
        return result

    # ------------------------------------------------------------ sla baseline
    if req.mode == "sla":
        return await _sla_turn(
            req, session, match, upstream, store, recorder, t0, bodies, raws
        )

    # ---------------------------------------------------------- self_context
    if req.mode == "self_context":
        store.begin(session)  # not evicted while this request runs
        try:
            return await _native_turn(
                req,
                store,
                session,
                match,
                conv,
                upstream,
                recorder,
                budget,
                t0,
                bodies,
                raws,
            )
        finally:
            store.end(session)

    return await xml_turn(
        req,
        store,
        session,
        match,
        conv,
        upstream,
        recorder,
        budget,
        t0,
        bodies,
        raws,
    )
