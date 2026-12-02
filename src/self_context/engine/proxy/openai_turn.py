"""Direct OpenAI passthrough turn handler (`mode == "passthrough"`).

Forwards non-streaming OpenAI chat requests directly to the upstream provider
without modifying history or injecting Self-Context prompts, while applying the
same session tracking, mid-conversation system-role normalization, and delivery
guards used across controlled benchmark arms.
"""

from __future__ import annotations

import time

from .adapters import (
    commit_from_upstream_calls,
    conversation_from,
    has_mid_system,
    openai_messages_for_passthrough,
)
from .delivery import (
    cap_message,
    delivery_guard_enabled,
    delivery_max_retries,
    delivery_note,
    delivery_problem,
)
from .ptypes import ProxyRequest, TurnResult, UpstreamReply
from .record import Recorder
from .session import SessionStore
from .turn_record import finalize_turn, proxy_version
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
        [tool.name for tool in req.tools],
        hint=req.session_key_hint,
        episode=req.episode_key,
    )
    session.n_turns += 1

    budget_key = (
        "max_tokens"
        if body.get("max_tokens")
        else (
            "max_completion_tokens"
            if body.get("max_completion_tokens")
            else None
        )
    )
    requested_max = body.get(budget_key) if budget_key else None
    if delivery_guard_enabled() and requested_max:
        # Upstream generates uncapped; cap_message enforces the limit on return.
        body.pop(budget_key, None)
    status, data = await upstream.raw(body)
    problems, spent_usages = [], []
    while (
        status == 200
        and isinstance(data, dict)
        and delivery_guard_enabled()
        and len(problems) < delivery_max_retries()
    ):
        choice = (data.get("choices") or [{}])[0]
        first_msg = choice.get("message") or {}
        problem = delivery_problem(
            choice.get("finish_reason"),
            first_msg.get("content") or "",
            first_msg.get("tool_calls"),
            requested_max,
            has_tools=bool(body.get("tools")),
        )
        if not problem:
            break
        problems.append(problem)
        spent_usages.append(data.get("usage") or {})
        retry_body = dict(body)
        retry_body["messages"] = list(body.get("messages") or []) + [
            {"role": "user", "content": delivery_note(problem, requested_max)}
        ]
        retry_status, retry_data = await upstream.raw(retry_body)
        if retry_status != 200 or not isinstance(retry_data, dict):
            break
        status, data = retry_status, retry_data
    if problems:
        edits.append(f"delivery guard: re-asked after {problems}")
        merged_usage = dict(data.get("usage") or {})
        for key in ("prompt_tokens", "completion_tokens"):
            merged_usage[key] = int(merged_usage.get(key) or 0) + sum(
                int(prev.get(key) or 0) for prev in spent_usages
            )
        merged_usage["total_tokens"] = (
            merged_usage["prompt_tokens"] + merged_usage["completion_tokens"]
        )
        merged_usage.pop("prompt_tokens_details", None)
        data["usage"] = merged_usage
    if status == 200 and isinstance(data, dict) and requested_max:
        choice = (data.get("choices") or [{}])[0]
        if cap_message(choice.setdefault("message", {}), choice, requested_max):
            edits.append(f"delivery capped to max_tokens={requested_max}")
    if requested_max and budget_key and body.get(budget_key) != requested_max:
        # Restore the harness's original max_tokens in the recorded trace body.
        body = dict(body, **{budget_key: requested_max})
    if status != 200 or not isinstance(data, dict):
        recorder.turn(
            {
                "proxy_version": proxy_version(),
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
    result.delivery = problems
    session.conversation = conversation_from(req)
    finalize_turn(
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
