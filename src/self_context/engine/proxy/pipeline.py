"""Top-level turn dispatcher routing requests to the active context mode.

``run_turn`` resolves (or creates) the persistent ``Session`` matching the
incoming conversation prefix, wraps the upstream ``ChatClient`` so every HTTP
attempt is recorded for audit traces, and dispatches to the selected mode:

- ``"self_context"`` -> :func:`.native_turn.run_self_context_turn`
- ``"passthrough"``  -> direct upstream chat with delivery guard
- ``"sla"``          -> :func:`.sla_turn.run_sla_turn`
- ``"window"`` / XML -> :func:`.xml_turn.xml_turn`
"""

from __future__ import annotations

import copy
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from .adapters import (
    commit_from_upstream_calls,
    conversation_from,
    openai_messages_for_passthrough,
)
from .delivery import cap_message, delivery_guard_enabled, guarded_chat
from .native_turn import run_self_context_turn
from .openai_turn import passthrough_openai
from .ptypes import ProxyRequest, TurnResult, UpstreamReply
from .record import Recorder
from .session import SessionStore
from .sla_turn import run_sla_turn
from .turn_helpers import (
    OPS_TOKEN_ALLOWANCE,
    accumulate_turn_usage,
    ctx_room,
)
from .turn_record import finalize_turn, write_full_trace
from .upstream import ChatClient, UpstreamError
from .xml_turn import xml_turn

# Retain _full_record alias for physical-ownership tests.
# pylint: disable-next=invalid-name
_full_record = write_full_trace

__all__ = [
    "_full_record",
    "passthrough_openai",
    "run_turn",
    "write_full_trace",
]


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

    async def chat(*args, **kwargs):
        """Record every upstream exchange and adapt output budgets to room."""
        # Delivery guard: the harness's own budget (not internal fixed ones such
        # as SLA's advisor) becomes uncapped upstream; if the remaining context
        # window cannot hold an unlimited default, clamp to the room reported by
        # the upstream server (never below what the harness asked for).
        requested_max = kwargs.get("max_tokens")
        if delivery_guard_enabled() and requested_max in harness_budgets:
            kwargs["max_tokens"] = None
        try:
            reply = await original_chat(*args, **kwargs)
        except UpstreamError as exc:
            room = ctx_room(str(exc))
            if not (
                room is not None
                and requested_max
                and (kwargs.get("max_tokens") or 1 << 30) > requested_max
            ):
                raise
            kwargs["max_tokens"] = max(requested_max, room)
            reply = await original_chat(*args, **kwargs)
        bodies.append(getattr(reply, "request_body", None))
        raw_reply = getattr(reply, "raw", None)
        raws.append(
            copy.deepcopy(raw_reply)
            if isinstance(raw_reply, dict)
            else (raw_reply or {"text": reply.text})
        )
        return reply

    tracked_upstream = _TurnUpstream(chat)
    tool_names = [tool.name for tool in req.tools]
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

    # --- Passthrough ---
    if req.mode == "passthrough":
        reply, problems = await guarded_chat(
            tracked_upstream,
            openai_messages_for_passthrough(req),
            req,
            model=None,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            stop=req.stop,
            tools=req.oai_tools or None,
            tool_choice=req.tool_choice,
        )
        raw = copy.deepcopy(reply.raw) if isinstance(reply.raw, dict) else None
        if raw and raw.get("choices"):
            choice = raw["choices"][0]
            if cap_message(
                choice.setdefault("message", {}), choice, req.max_tokens
            ):
                problems.append("capped")
                first_msg = choice["message"]
                reply.text, reply.tool_calls = (
                    first_msg.get("content") or "",
                    list(first_msg.get("tool_calls") or []),
                )
        accumulate_turn_usage(reply, raw, raws)
        commit = commit_from_upstream_calls(reply)
        result = TurnResult(
            commit=commit,
            reply=reply,
            mode=req.mode,
            session_id=session.session_id,
            session_match=match,
            n_ops=0,
        )
        result.delivery = problems
        result.raw_openai = raw
        result.upstream_bodies, result.upstream_raws = bodies, raws
        finalize_turn(req, store, session, recorder, result, t0)
        return result

    # --- SLA Baseline ---
    if req.mode == "sla":
        return await run_sla_turn(
            req,
            session,
            match,
            tracked_upstream,
            store,
            recorder,
            t0,
            bodies,
            raws,
        )

    # --- Self-Context ---
    if req.mode == "self_context":
        store.begin(session)  # pin session against eviction while active
        try:
            return await run_self_context_turn(
                req,
                store,
                session,
                match,
                conv,
                tracked_upstream,
                recorder,
                budget,
                t0,
                bodies,
                raws,
            )
        finally:
            store.end(session)

    # --- Flat XML / Window Ablations ---
    return await xml_turn(
        req,
        store,
        session,
        match,
        conv,
        tracked_upstream,
        recorder,
        budget,
        t0,
        bodies,
        raws,
    )
