"""Dispatch: extracted engine implementation."""

from __future__ import annotations

import time

from .adapters import (
    commit_from_upstream_calls,
    conversation_from,
    has_mid_system,
    openai_messages_for_passthrough,
)
from .delivery import (
    _guard_on,
    _guard_tries,
    cap_message,
    delivery_note,
    delivery_problem,
)
from .ptypes import ProxyRequest, TurnResult, UpstreamReply
from .record import Recorder
from .session import SessionStore
from .turn_record import _finish, _version
from .upstream import RawChatClient


async def passthrough_openai(
    req: ProxyRequest,
    store: SessionStore,
    upstream: RawChatClient,
    recorder: Recorder,
) -> tuple[int, object, TurnResult | None]:
    """Forward OpenAI fields with configured delivery adjustments."""
    t0 = time.time()
    body = dict(req.raw_body or {})
    edits = []
    up_model = getattr(upstream, "model", "") or ""
    if up_model and body.get("model") != up_model:
        edits.append(f"model {body.get("model")!r} -> {up_model!r}")
        body["model"] = up_model
    if has_mid_system(body.get("messages") or []):
        body["messages"] = openai_messages_for_passthrough(req)
        edits.append("mid-conversation system message re-roled to user")

    session, match = store.resolve(
        req.messages,
        req.mode,
        req.model,
        req.system,
        [t.name for t in req.tools],
        hint=req.session_key_hint,
        episode=req.episode_key,
    )
    session.n_turns += 1

    key = (
        "max_tokens"
        if body.get("max_tokens")
        else (
            "max_completion_tokens"
            if body.get("max_completion_tokens")
            else None
        )
    )
    want = body.get(key) if key else None
    if _guard_on() and want:
        body.pop(
            key, None
        )  # upstream unlimited; the cap is applied on delivery
    status, data = await upstream.raw(body)
    probs, spent = [], []
    while (
        status == 200
        and isinstance(data, dict)
        and _guard_on()
        and len(probs) < _guard_tries()
    ):
        ch = (data.get("choices") or [{}])[0]
        m0 = ch.get("message") or {}
        p = delivery_problem(
            ch.get("finish_reason"),
            m0.get("content") or "",
            m0.get("tool_calls"),
            want,
            has_tools=bool(body.get("tools")),
        )
        if not p:
            break
        probs.append(p)
        spent.append(data.get("usage") or {})
        b2 = dict(body)
        b2["messages"] = list(body.get("messages") or []) + [
            {"role": "user", "content": delivery_note(p, want)}
        ]
        s2, d2 = await upstream.raw(b2)
        if s2 != 200 or not isinstance(d2, dict):
            break
        status, data = s2, d2
    if probs:
        edits.append(f"delivery guard: re-asked after {probs}")
        u = dict(data.get("usage") or {})
        for k in ("prompt_tokens", "completion_tokens"):
            u[k] = int(u.get(k) or 0) + sum(int(x.get(k) or 0) for x in spent)
        u["total_tokens"] = u["prompt_tokens"] + u["completion_tokens"]
        u.pop("prompt_tokens_details", None)
        data["usage"] = u
    if status == 200 and isinstance(data, dict) and want:
        ch = (data.get("choices") or [{}])[0]
        if cap_message(ch.setdefault("message", {}), ch, want):
            edits.append(f"delivery capped to max_tokens={want}")
    if want and key and body.get(key) != want:
        body = dict(
            body, **{key: want}
        )  # the trace shows what the harness asked for
    if status != 200 or not isinstance(data, dict):
        recorder.turn(
            {
                "proxy_version": _version(),
                "ts": time.time(),
                "wire": req.wire,
                "mode": req.mode,
                "session_id": session.session_id,
                "session_match": match,
                "turn": session.n_turns,
                "upstream_status": status,
                "error": str(data)[:400],
                "body_edits": edits,
            }
        )
        return status, data, None
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    usage = data.get("usage") or {}
    reply = UpstreamReply(
        text=msg.get("content") or "",
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        reasoning=msg.get("reasoning_content") or "",
        raw=data,
        tool_calls=list(msg.get("tool_calls") or []),
        request_body=body,
    )
    result = TurnResult(
        commit=commit_from_upstream_calls(reply),
        reply=reply,
        mode=req.mode,
        session_id=session.session_id,
        session_match=match,
        n_ops=0,
    )
    result.upstream_bodies, result.upstream_raws = [body], [data]
    result.body_edits = edits
    result.delivery = probs
    session.conversation = conversation_from(req)
    _finish(
        req,
        store,
        session,
        recorder,
        result,
        t0,
        assistant_override={
            "role": "assistant",
            "content": msg.get("content"),
            "tool_calls": msg.get("tool_calls"),
        },
    )
    return status, data, result
