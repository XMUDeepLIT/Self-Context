"""Native turn pipeline for self-managed graph and whole-turn history edits."""

from __future__ import annotations

import copy
import json

from ..parse import parse_operations
from .adapters import (
    commit_from_upstream_calls,
    openai_messages_for_passthrough,
)
from .delivery import (
    _CALL_MARKUP,
    _guard_on,
    _guard_tries,
    cap_delivery,
    delivery_note,
    delivery_problem,
)
from .native import (
    ORIGINAL_MAX_CHARS,
    REPEAT_NOTE,
    REPEAT_NOTE_EARLIER,
    VERIFY_NOTE,
    action_name,
    action_signature,
    build_native,
    find_repeat,
    graph_block_text,
    long_nodes,
    no_delete,
    originals_key,
    parse_graph_ops,
    strip_graph_block,
    terminal_actions,
)
from .native import _size as _native_size
from .native_limits import _model_window
from .native_ops import (
    _declared,
    _example_sigs,
    _fresh_ops,
    _graph_call_ops,
    _op_sig,
    _take_folds,
    _take_graph_calls,
)
from .ptypes import Commit, TurnResult
from .settings import current_settings
from .turn_helpers import (
    OPS_TOKEN_ALLOWANCE,
    _account_all_calls,
    _gen_extra,
    _split_reviews,
)
from .turn_record import _finish


def _has_progress_op(ops: list[dict]) -> bool:
    """Return whether any operation adds or upserts a node."""
    return any((op.get("op") or "").lower() in ("add", "upsert") for op in ops)


def _build_self_info(session, req, turn_no: int) -> dict | None:
    """Assemble live context-budget telemetry for self-managed context turns."""
    if not current_settings().self_managed_context:
        return None
    return {
        "window": _model_window(),
        "ctx_tokens": session.last_prompt_tokens,
        "last_chars": session.last_request_chars,
        # Given only when the previous request shed turns.
        "floor_per_char": (
            getattr(session, "full_per_char", 0.0)
            if session.last_n_shed
            else 0.0
        ),
        "reserve": (req.max_tokens + OPS_TOKEN_ALLOWANCE)
        if req.max_tokens
        else 0,
        "since_graph_change": (
            turn_no - session.last_graph_change_turn if turn_no > 1 else None
        ),
        "repeat_of": session.repeat_of,
        "long_nodes": session.long_nodes,
        "out_budget": current_settings().runtime.output_token_budget,
        "out_used": session.out_tokens,
    }


def _shared_prefix_stats(session, messages: list[dict]) -> tuple[int, int]:
    """Measure character prefix reuse across consecutive upstream requests."""
    serial = json.dumps(messages[:-1], ensure_ascii=False)
    prev = session.prev_upstream
    lcp = 0
    for left, right in zip(prev, serial):
        if left != right:
            break
        lcp += 1
    session.prev_upstream = serial
    return lcp, len(serial)


async def _chat_turn(
    upstream, messages: list[dict], req, upstream_max: int | None
):
    """Dispatch one generation turn with the request's sampling and tools."""
    return await upstream.chat(
        messages,
        model=None,
        max_tokens=upstream_max,
        temperature=req.temperature,
        stop=req.stop or None,
        extra=_gen_extra(req),
        tools=req.oai_tools or None,
        tool_choice=req.tool_choice,
    )


def _build_followup_messages(
    messages: list[dict],
    text: str,
    tool_calls: list[dict] | None,
    user_note: str,
    tool_placeholder: str,
) -> list[dict]:
    """Append an assistant turn ( answering any tool calls) plus a user note."""
    if tool_calls:
        return (
            messages
            + [
                {
                    "role": "assistant",
                    "content": text or None,
                    "tool_calls": tool_calls,
                }
            ]
            + [
                {
                    "role": "tool",
                    "tool_call_id": call.get("id"),
                    "content": tool_placeholder,
                }
                for call in tool_calls
            ]
            + [{"role": "user", "content": user_note}]
        )
    return messages + [
        {"role": "assistant", "content": text},
        {"role": "user", "content": user_note},
    ]


def _apply_incremental_ops(
    session,
    candidates: list[dict],
    extra_ops: list[dict],
    seen: set,
    errors: list,
    ops: list[dict],
    *,
    turn_no: int,
    update_change_turn: bool = False,
    update_progress_turn: bool = False,
) -> list[dict]:
    """Deduplicate, fold-filter, and apply follow-up operations in order."""
    fresh = _fresh_ops(seen, candidates)
    merged = no_delete(_take_folds(session, _split_reviews(fresh)[0])) + list(
        extra_ops
    )
    if not merged:
        return ops
    errors += session.graph.apply(merged, session.n_turns)
    seen.update(_op_sig(op) for op in merged)
    session.last_errors = errors
    if update_change_turn:
        session.last_graph_change_turn = turn_no
    if update_progress_turn and _has_progress_op(merged):
        session.last_progress_turn = turn_no
    return ops + merged


def _record_original_reply(
    session,
    *,
    text: str,
    clean: str,
    graph_only: str,
    tool_calls: list[dict] | None,
    capped: bool,
) -> None:
    """Store the model's <graph>-bearing reply for lossless history replay."""
    if text == clean and graph_only == text:
        return
    if graph_only != text:
        original = graph_only.rstrip() + "\n\n" + clean
    elif capped:
        block = graph_block_text(text)
        original = (block + "\n\n" + clean) if block else None
    else:
        original = text
    key = originals_key(clean, tool_calls)
    if original is not None and key and len(original) <= ORIGINAL_MAX_CHARS:
        session.originals[key] = original


async def _native_turn(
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
) -> TurnResult:
    """Process native conversation messages and graph operations."""
    if current_settings().graph_enabled and not session.graph.order:
        session.graph.add(
            "g", conv.goal or "(no task text)", turn=0, type="goal"
        )
    base = openai_messages_for_passthrough(req)
    turn_no = 1 + sum(1 for m in base if m.get("role") == "assistant")
    stalled = turn_no - session.last_progress_turn >= 3 or session.repeat_last
    event_ckpt = (
        turn_no > 1
        and turn_no - session.last_checkpoint_turn >= 3
        and (stalled or turn_no - session.last_checkpoint_turn >= 8)
    )
    if event_ckpt:
        session.last_checkpoint_turn = turn_no

    messages, n_shed = build_native(
        base,
        session.graph,
        budget,
        session.last_errors,
        session.originals,
        session.folded,
        session.fold_notes,
        event_ckpt,
        _build_self_info(session, req, turn_no),
    )
    session.n_window_sheds += int(
        bool(
            current_settings().self_managed_context
            and n_shed > session.last_n_shed
        )
    )
    session.last_n_shed = n_shed
    prefix_reuse = _shared_prefix_stats(session, messages)
    upstream_max = (
        (req.max_tokens + OPS_TOKEN_ALLOWANCE) if req.max_tokens else None
    )

    reply = await _chat_turn(upstream, messages, req, upstream_max)
    text = reply.text or ""
    ops = parse_graph_ops(text)
    if not ops and "<graph" in (reply.reasoning or ""):
        ops = [
            op
            for op in parse_operations(reply.reasoning)
            if _op_sig(op) not in _example_sigs()
        ]
    seen = {_op_sig(op) for op in ops}
    ops = no_delete(_take_folds(session, _split_reviews(ops)[0]))
    if current_settings().concise_nodes:
        session.long_nodes = long_nodes(ops)
    if _has_progress_op(ops):
        session.last_progress_turn = turn_no
    if ops:
        session.last_graph_change_turn = turn_no

    session.last_prompt_tokens = int(getattr(reply, "prompt_tokens", 0) or 0)
    session.last_request_chars = _native_size(messages)
    if (
        current_settings().self_managed_context
        and not n_shed
        and session.last_prompt_tokens
        and session.last_request_chars
    ):
        session.full_per_char = (
            session.last_prompt_tokens / session.last_request_chars
        )
    errors = session.graph.apply(ops, session.n_turns) if ops else []
    session.last_errors = errors
    session.n_ops_applied += len(ops)
    session.n_op_errors += len(errors)

    declared_tools = _declared(req)
    graph_calls = _take_graph_calls(reply, declared_tools)
    if graph_calls:
        session.n_graph_tool_calls = getattr(
            session, "n_graph_tool_calls", 0
        ) + len(graph_calls)
        ops = _apply_incremental_ops(
            session,
            [op for call in graph_calls for op in parse_operations(call)],
            [],
            seen,
            errors,
            ops,
            turn_no=turn_no,
            update_change_turn=True,
            update_progress_turn=True,
        )

    clean = strip_graph_block(text)
    graph_only = text
    if (
        (not clean.strip() or (graph_calls and req.oai_tools))
        and not reply.tool_calls
        and reply.finish_reason != "length"
    ):
        session.n_continuations += 1
        cont = messages + [
            {"role": "assistant", "content": text},
            {
                "role": "user",
                "content": "Graph recorded. Now reply exactly as "
                "instructed, with no <graph> block.",
            },
        ]
        reply = await _chat_turn(upstream, cont, req, upstream_max)
        extra_ops = _graph_call_ops(session, reply, declared_tools, seen)
        ops = _apply_incremental_ops(
            session,
            parse_graph_ops(reply.text or ""),
            extra_ops,
            seen,
            errors,
            ops,
            turn_no=turn_no,
        )
        text = reply.text or ""
        clean = strip_graph_block(text)

    repeat_turn, adjacent = find_repeat(
        base, action_signature(clean, reply.tool_calls)
    )
    if (
        repeat_turn
        and not adjacent
        and not current_settings().repeat_earlier_actions
    ):
        repeat_turn = 0
    session.repeat_last = bool(repeat_turn)
    session.repeat_of = 0
    if (
        repeat_turn
        and current_settings().self_managed_context
        and not current_settings().block_self_context_repeats
    ):
        session.repeat_of = repeat_turn
        repeat_turn = 0
    if repeat_turn:
        session.n_repeats_blocked += 1
        note = (REPEAT_NOTE if adjacent else REPEAT_NOTE_EARLIER).format(
            k=repeat_turn
        )
        retry = _build_followup_messages(
            messages,
            text,
            reply.tool_calls,
            note,
            "(not run: identical to an earlier call)",
        )
        again = await _chat_turn(upstream, retry, req, upstream_max)
        g_more = _graph_call_ops(session, again, declared_tools, seen)
        a_text = again.text or ""
        a_clean = strip_graph_block(a_text)
        if a_clean.strip() or again.tool_calls:
            ops = _apply_incremental_ops(
                session,
                parse_graph_ops(a_text),
                g_more,
                seen,
                errors,
                ops,
                turn_no=turn_no,
            )
            reply, text, clean, graph_only = again, a_text, a_clean, a_text

    if (
        current_settings().verify_terminal_actions
        and not session.verified
        and action_name(clean, reply.tool_calls) in terminal_actions()
    ):
        session.verified = True
        session.n_verify += 1
        retry = _build_followup_messages(
            messages,
            text,
            reply.tool_calls,
            VERIFY_NOTE,
            "(not run yet: pre-submit check)",
        )
        again = await _chat_turn(upstream, retry, req, upstream_max)
        g_more = _graph_call_ops(session, again, declared_tools, seen)
        a_text = again.text or ""
        a_clean = strip_graph_block(a_text)
        if a_clean.strip() or again.tool_calls:
            ops = _apply_incremental_ops(
                session,
                parse_graph_ops(a_text),
                g_more,
                seen,
                errors,
                ops,
                turn_no=turn_no,
                update_progress_turn=True,
            )
            reply, text, clean, graph_only = again, a_text, a_clean, a_text

    delivery = []
    while _guard_on() and len(delivery) < _guard_tries():
        prob = delivery_problem(
            reply.finish_reason,
            clean,
            reply.tool_calls,
            req.max_tokens,
            has_tools=bool(req.oai_tools),
        )
        if (
            not prob
            and req.oai_tools
            and not reply.tool_calls
            and _CALL_MARKUP.search(text or "")
        ):
            prob = "malformed"
        if (
            not prob
            and req.oai_tools
            and not reply.tool_calls
            and ops
            and not delivery
            and len(clean.strip())
            < current_settings().delivery.no_action_max_chars
        ):
            prob = "no_action"
        if not prob:
            break
        delivery.append(prob)
        again = await _chat_turn(
            upstream,
            messages
            + [
                {"role": "user", "content": delivery_note(prob, req.max_tokens)}
            ],
            req,
            upstream_max,
        )
        g_more = _graph_call_ops(session, again, declared_tools, seen)
        a_text = again.text or ""
        ops = _apply_incremental_ops(
            session,
            parse_graph_ops(a_text),
            g_more,
            seen,
            errors,
            ops,
            turn_no=turn_no,
            update_change_turn=True,
        )
        reply, text, clean, graph_only = (
            again,
            a_text,
            strip_graph_block(a_text),
            a_text,
        )

    session.n_delivery_retries = getattr(
        session, "n_delivery_retries", 0
    ) + len(delivery)
    capped_text, capped_calls, capped = cap_delivery(
        clean, reply.tool_calls, req.max_tokens
    )
    if capped:
        delivery.append("capped")
        clean = capped_text
        reply.tool_calls = capped_calls
        if isinstance(reply.raw, dict) and reply.raw.get("choices"):
            choice = reply.raw["choices"][0]
            msg_obj = choice.setdefault("message", {})
            if capped_calls:
                msg_obj["tool_calls"] = capped_calls
            else:
                msg_obj.pop("tool_calls", None)
            choice["finish_reason"] = "length"

    _record_original_reply(
        session,
        text=text,
        clean=clean,
        graph_only=graph_only,
        tool_calls=reply.tool_calls,
        capped=capped,
    )

    commit = Commit(text=clean, calls=commit_from_upstream_calls(reply).calls)
    raw = copy.deepcopy(reply.raw) if isinstance(reply.raw, dict) else None
    if raw and raw.get("choices"):
        raw["choices"][0].setdefault("message", {})["content"] = (
            clean if (clean or not reply.tool_calls) else None
        )
    result = TurnResult(
        commit=commit,
        reply=reply,
        mode=req.mode,
        session_id=session.session_id,
        session_match=match,
        n_ops=len(ops),
        op_errors=[f"{e.op}:{e.target}:{e.reason}" for e in errors],
        graph_stats=session.graph.stats(),
        n_dropped=n_shed,
        rewritten_messages=messages,
    )
    result.delivery = delivery
    _account_all_calls(reply, raw, raws)
    session.out_tokens += int(reply.completion_tokens or 0)
    result.raw_openai = raw
    result.prefix_reuse = prefix_reuse
    result.upstream_bodies, result.upstream_raws = bodies, raws
    msg = (raw or {}).get("choices", [{}])[0].get("message", {}) if raw else {}
    _finish(
        req,
        store,
        session,
        recorder,
        result,
        t0,
        assistant_override=(
            {
                "role": "assistant",
                "content": msg.get("content"),
                "tool_calls": msg.get("tool_calls"),
            }
            if req.wire == "openai" and raw
            else None
        ),
    )
    return result
