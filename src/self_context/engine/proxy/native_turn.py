"""End-to-end Self-Context turn pipeline (`mode == "self_context"`).

Each turn executes five clear stages between the native harness and upstream:

1. **Synthesize Context (`c_t = F_t (+) G_t`)**: Initialize the root goal node
   if needed, evaluate checkpoint triggers, and call ``build_native(...)``.
2. **Generate & Extract Operations**: Dispatch upstream generation with extra
   token headroom for ``<graph>`` markup, parse text/reasoning/tool-call graph
   operations, update ``session.folded`` and ``session.graph``, and strip
   ``<graph>`` blocks from the harness-facing reply.
3. **Follow-Up Guards**: Handle graph-only continuations (when the model wrote
   only ``<graph>`` without an action), optional duplicate-action blocking, and
   optional terminal-submission verification.
4. **Delivery Guard & Token Cap**: Repair truncated/empty/malformed outputs and
   cap delivered text and tool calls to the harness's ``max_tokens``.
5. **Archive & Finalize**: Store the original ``<graph>``-bearing reply for
   lossless history replay on turn ``t+1`` and persist trace diagnostics.
"""

from __future__ import annotations

import copy
import json

from ..parse import parse_operations
from .adapters import (
    commit_from_upstream_calls,
    openai_messages_for_passthrough,
)
from .delivery import (
    CALL_MARKUP_RE,
    cap_delivery,
    delivery_guard_enabled,
    delivery_max_retries,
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
    serialized_size,
    strip_graph_block,
    terminal_actions,
)
from .native_limits import model_context_window
from .native_ops import (
    apply_fold_operations,
    consume_graph_tool_calls,
    declared_tool_names,
    example_op_signatures,
    extract_graph_call_ops,
    filter_fresh_operations,
    operation_signature,
)
from .ptypes import Commit, TurnResult
from .settings import current_settings
from .turn_helpers import (
    OPS_TOKEN_ALLOWANCE,
    accumulate_turn_usage,
    generation_extras,
    split_review_ops,
)
from .turn_record import finalize_turn

# --- Telemetry & Upstream Helpers ---


def _has_progress_op(ops: list[dict]) -> bool:
    """Return whether any operation adds or upserts a node."""
    return any((op.get("op") or "").lower() in ("add", "upsert") for op in ops)


def _build_self_info(session, req, turn_no: int) -> dict | None:
    """Assemble live context-budget telemetry for self-managed context turns."""
    if not current_settings().self_managed_context:
        return None
    return {
        "window": model_context_window(),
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
        extra=generation_extras(req),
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
    """Append an assistant turn (answering any tool calls) plus a user note."""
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


# --- Incremental Graph & Original-Reply Bookkeeping ---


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
    fresh = filter_fresh_operations(seen, candidates)
    merged = no_delete(
        apply_fold_operations(session, split_review_ops(fresh)[0])
    ) + list(extra_ops)
    if not merged:
        return ops
    errors += session.graph.apply(merged, session.n_turns)
    seen.update(operation_signature(op) for op in merged)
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
    """Store the model's ``<graph>``-bearing reply for lossless replay."""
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


# --- Main Self-Context Turn Entry Point ---


async def run_self_context_turn(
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
    """Process one ``self_context`` turn over native conversation messages."""
    # 1. Synthesize effective context c_t = F_t (+) G_t
    if current_settings().graph_enabled and not session.graph.order:
        session.graph.add(
            "g", conv.goal or "(no task text)", turn=0, type="goal"
        )
    base = openai_messages_for_passthrough(req)
    turn_no = 1 + sum(1 for msg in base if msg.get("role") == "assistant")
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

    # 2. Generate & apply working-graph / fold operations
    reply = await _chat_turn(upstream, messages, req, upstream_max)
    text = reply.text or ""
    ops = parse_graph_ops(text)
    if not ops and "<graph" in (reply.reasoning or ""):
        ops = [
            op
            for op in parse_operations(reply.reasoning)
            if operation_signature(op) not in example_op_signatures()
        ]
    seen = {operation_signature(op) for op in ops}
    ops = no_delete(apply_fold_operations(session, split_review_ops(ops)[0]))
    if current_settings().concise_nodes:
        session.long_nodes = long_nodes(ops)
    if _has_progress_op(ops):
        session.last_progress_turn = turn_no
    if ops:
        session.last_graph_change_turn = turn_no

    session.last_prompt_tokens = int(getattr(reply, "prompt_tokens", 0) or 0)
    session.last_request_chars = serialized_size(messages)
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

    declared_tools = declared_tool_names(req)
    graph_calls = consume_graph_tool_calls(reply, declared_tools)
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

    # 3. Follow-up guards (graph-only continuation, repeat check, pre-submit)
    clean = strip_graph_block(text)
    graph_only = text
    if (
        (not clean.strip() or (graph_calls and req.oai_tools))
        and not reply.tool_calls
        and reply.finish_reason != "length"
    ):
        session.n_continuations += 1
        continuation_messages = messages + [
            {"role": "assistant", "content": text},
            {
                "role": "user",
                "content": "Graph recorded. Now reply exactly as "
                "instructed, with no <graph> block.",
            },
        ]
        reply = await _chat_turn(
            upstream, continuation_messages, req, upstream_max
        )
        extra_ops = extract_graph_call_ops(session, reply, declared_tools, seen)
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
        extra_graph_ops = extract_graph_call_ops(
            session, again, declared_tools, seen
        )
        retry_text = again.text or ""
        retry_clean = strip_graph_block(retry_text)
        if retry_clean.strip() or again.tool_calls:
            ops = _apply_incremental_ops(
                session,
                parse_graph_ops(retry_text),
                extra_graph_ops,
                seen,
                errors,
                ops,
                turn_no=turn_no,
            )
            reply, text, clean, graph_only = (
                again,
                retry_text,
                retry_clean,
                retry_text,
            )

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
        extra_graph_ops = extract_graph_call_ops(
            session, again, declared_tools, seen
        )
        retry_text = again.text or ""
        retry_clean = strip_graph_block(retry_text)
        if retry_clean.strip() or again.tool_calls:
            ops = _apply_incremental_ops(
                session,
                parse_graph_ops(retry_text),
                extra_graph_ops,
                seen,
                errors,
                ops,
                turn_no=turn_no,
                update_progress_turn=True,
            )
            reply, text, clean, graph_only = (
                again,
                retry_text,
                retry_clean,
                retry_text,
            )

    # 4. Delivery validation, repair retries, and whole-call token capping
    delivery = []
    while delivery_guard_enabled() and len(delivery) < delivery_max_retries():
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
            and CALL_MARKUP_RE.search(text or "")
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
        extra_graph_ops = extract_graph_call_ops(
            session, again, declared_tools, seen
        )
        retry_text = again.text or ""
        ops = _apply_incremental_ops(
            session,
            parse_graph_ops(retry_text),
            extra_graph_ops,
            seen,
            errors,
            ops,
            turn_no=turn_no,
            update_change_turn=True,
        )
        reply, text, clean, graph_only = (
            again,
            retry_text,
            strip_graph_block(retry_text),
            retry_text,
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

    # 5. Archive original reply and finalize turn trace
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
        op_errors=[f"{err.op}:{err.target}:{err.reason}" for err in errors],
        graph_stats=session.graph.stats(),
        n_dropped=n_shed,
        rewritten_messages=messages,
    )
    result.delivery = delivery
    accumulate_turn_usage(reply, raw, raws)
    session.out_tokens += int(reply.completion_tokens or 0)
    result.raw_openai = raw
    result.prefix_reuse = prefix_reuse
    result.upstream_bodies, result.upstream_raws = bodies, raws
    msg = (raw or {}).get("choices", [{}])[0].get("message", {}) if raw else {}
    finalize_turn(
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


# Backward-compatible alias retained for internal callers and unit tests.
# pylint: disable-next=invalid-name
_native_turn = run_self_context_turn
