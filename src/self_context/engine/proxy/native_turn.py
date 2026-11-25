"""Native turn: extracted engine implementation."""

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

    self_info = None
    if current_settings().self_managed_context:
        self_info = {
            "window": _model_window(),
            "ctx_tokens": session.last_prompt_tokens,
            "last_chars": session.last_request_chars,
            # given only when the previous request shed turns
            "floor_per_char": (
                getattr(session, "full_per_char", 0.0)
                if session.last_n_shed
                else 0.0
            ),
            "reserve": (req.max_tokens + OPS_TOKEN_ALLOWANCE)
            if req.max_tokens
            else 0,
            "since_graph_change": (
                turn_no - session.last_graph_change_turn
                if turn_no > 1
                else None
            ),
            "repeat_of": session.repeat_of,
            "long_nodes": session.long_nodes,
            "out_budget": current_settings().runtime.output_token_budget,
            "out_used": session.out_tokens,
        }
    messages, n_shed = build_native(
        base,
        session.graph,
        budget,
        session.last_errors,
        session.originals,
        session.folded,
        session.fold_notes,
        event_ckpt,
        self_info,
    )
    session.n_window_sheds += int(
        bool(
            current_settings().self_managed_context
            and n_shed > session.last_n_shed
        )
    )
    session.last_n_shed = n_shed
    # Measure the shared prefix of consecutive upstream requests.
    serial = json.dumps(
        messages[:-1], ensure_ascii=False
    )  # all but the graph tail
    prev = session.prev_upstream
    lcp = 0
    for a, b in zip(prev, serial):
        if a != b:
            break
        lcp += 1
    session.prev_upstream = serial
    prefix_reuse = (lcp, len(serial))
    upstream_max = (
        (req.max_tokens + OPS_TOKEN_ALLOWANCE) if req.max_tokens else None
    )
    reply = await upstream.chat(
        messages,
        model=None,
        max_tokens=upstream_max,
        temperature=req.temperature,
        stop=req.stop or None,
        extra=_gen_extra(req),
        tools=req.oai_tools or None,
        tool_choice=req.tool_choice,
    )
    text = reply.text or ""
    ops = parse_graph_ops(text)  # every <graph> block, in order
    if not ops and "<graph" in (reply.reasoning or ""):
        ops = parse_operations(
            reply.reasoning
        )  # a thinking model may put it there

        ops = [o for o in ops if _op_sig(o) not in _example_sigs()]
    # Apply each distinct operation at most once per turn, including retries.
    seen = {_op_sig(o) for o in ops}
    ops = _take_folds(session, _split_reviews(ops)[0])

    ops = no_delete(ops)  # nodes are never deleted, only marked dead
    if current_settings().concise_nodes:
        session.long_nodes = long_nodes(ops)
    if any((o.get("op") or "").lower() in ("add", "upsert") for o in ops):
        session.last_progress_turn = turn_no
    if ops:
        session.last_graph_change_turn = turn_no
    session.last_prompt_tokens = int(getattr(reply, "prompt_tokens", 0) or 0)
    session.last_request_chars = _native_size(
        messages
    )  # same request, for tokens-per-char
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

    graph_calls = _take_graph_calls(reply, _declared(req))
    if graph_calls:
        session.n_graph_tool_calls = getattr(
            session, "n_graph_tool_calls", 0
        ) + len(graph_calls)
        more = _fresh_ops(
            seen, [o for c in graph_calls for o in parse_operations(c)]
        )
        more = no_delete(_take_folds(session, _split_reviews(more)[0]))
        if more:
            errors += session.graph.apply(more, session.n_turns)
            seen.update(_op_sig(o) for o in more)
            session.last_errors = errors
            ops = ops + more
            session.last_graph_change_turn = turn_no
            if any(
                (o.get("op") or "").lower() in ("add", "upsert") for o in more
            ):
                session.last_progress_turn = turn_no
    clean = strip_graph_block(text)
    graph_only = text
    if (
        (not clean.strip() or (graph_calls and req.oai_tools))
        and not reply.tool_calls
        and reply.finish_reason != "length"
    ):
        # Request an action after a graph-only reply; its operations are already
        # applied.
        session.n_continuations += 1
        cont = messages + [
            {"role": "assistant", "content": text},
            {
                "role": "user",
                "content": "Graph recorded. Now reply exactly as "
                "instructed, with no <graph> block.",
            },
        ]
        reply = await upstream.chat(
            cont,
            model=None,
            max_tokens=upstream_max,
            temperature=req.temperature,
            stop=req.stop or None,
            extra=_gen_extra(req),
            tools=req.oai_tools or None,
            tool_choice=req.tool_choice,
        )
        more = _fresh_ops(seen, parse_graph_ops(reply.text or ""))
        more = no_delete(_take_folds(session, _split_reviews(more)[0]))
        more = more + _graph_call_ops(
            session, reply, _declared(req), seen
        )  # its graph tool calls too
        if more:
            errors += session.graph.apply(more, session.n_turns)
            seen.update(_op_sig(o) for o in more)
            session.last_errors = errors
            ops = ops + more
        text = reply.text or ""
        clean = strip_graph_block(text)
    # Ask once for a replacement when the repeat guard rejects an action.
    k, adjacent = find_repeat(base, action_signature(clean, reply.tool_calls))
    # Ignore nonadjacent repeats unless SELF_CONTEXT_REPEAT_EARLIER is enabled.
    if k and not adjacent and not current_settings().repeat_earlier_actions:
        k = 0  # SELF_CONTEXT_REPEAT_EARLIER enables nonadjacent repeat checks
    session.repeat_last = bool(k)
    session.repeat_of = 0

    if (
        k
        and current_settings().self_managed_context
        and not current_settings().block_self_context_repeats
    ):
        # Report the repeat next turn instead of blocking it.
        session.repeat_of = k
        k = 0
    if k:
        session.n_repeats_blocked += 1
        note = (REPEAT_NOTE if adjacent else REPEAT_NOTE_EARLIER).format(k=k)
        retry = messages + [
            {
                "role": "assistant",
                "content": text,
                **(
                    {"tool_calls": reply.tool_calls} if reply.tool_calls else {}
                ),
            },
            {"role": "user", "content": note},
        ]
        if (
            reply.tool_calls
        ):  # an assistant tool call must be answered before a user turn
            retry = (
                messages
                + [
                    {
                        "role": "assistant",
                        "content": text or None,
                        "tool_calls": reply.tool_calls,
                    }
                ]
                + [
                    {
                        "role": "tool",
                        "tool_call_id": c.get("id"),
                        "content": "(not run: identical to an earlier call)",
                    }
                    for c in reply.tool_calls
                ]
                + [{"role": "user", "content": note}]
            )
        again = await upstream.chat(
            retry,
            model=None,
            max_tokens=upstream_max,
            temperature=req.temperature,
            stop=req.stop or None,
            extra=_gen_extra(req),
            tools=req.oai_tools or None,
            tool_choice=req.tool_choice,
        )
        g_more = _graph_call_ops(
            session, again, _declared(req), seen
        )  # never hand a graph call on
        a_text = again.text or ""
        a_clean = strip_graph_block(a_text)
        if a_clean.strip() or again.tool_calls:
            more = _fresh_ops(seen, parse_graph_ops(a_text))
            more = (
                no_delete(_take_folds(session, _split_reviews(more)[0]))
                + g_more
            )
            if more:
                errors += session.graph.apply(more, session.n_turns)
                seen.update(_op_sig(o) for o in more)
                session.last_errors = errors
                ops = ops + more
            reply, text, clean, graph_only = again, a_text, a_clean, a_text
    # Request one pre-submit check per episode; accept the second reply.

    if (
        current_settings().verify_terminal_actions
        and not session.verified
        and action_name(clean, reply.tool_calls) in terminal_actions()
    ):
        session.verified = True
        session.n_verify += 1
        retry = messages + [
            {
                "role": "assistant",
                "content": text,
                **(
                    {"tool_calls": reply.tool_calls} if reply.tool_calls else {}
                ),
            },
            {"role": "user", "content": VERIFY_NOTE},
        ]
        if reply.tool_calls:
            retry = (
                messages
                + [
                    {
                        "role": "assistant",
                        "content": text or None,
                        "tool_calls": reply.tool_calls,
                    }
                ]
                + [
                    {
                        "role": "tool",
                        "tool_call_id": c.get("id"),
                        "content": "(not run yet: pre-submit check)",
                    }
                    for c in reply.tool_calls
                ]
                + [{"role": "user", "content": VERIFY_NOTE}]
            )
        again = await upstream.chat(
            retry,
            model=None,
            max_tokens=upstream_max,
            temperature=req.temperature,
            stop=req.stop or None,
            extra=_gen_extra(req),
            tools=req.oai_tools or None,
            tool_choice=req.tool_choice,
        )
        g_more = _graph_call_ops(
            session, again, _declared(req), seen
        )  # never hand a graph call on
        a_text = again.text or ""
        a_clean = strip_graph_block(a_text)
        if a_clean.strip() or again.tool_calls:
            more = _fresh_ops(seen, parse_graph_ops(a_text))
            more = (
                no_delete(_take_folds(session, _split_reviews(more)[0]))
                + g_more
            )
            if more:
                errors += session.graph.apply(more, session.n_turns)
                seen.update(_op_sig(o) for o in more)
                session.last_errors = errors
                ops = ops + more
                if any(
                    (o.get("op") or "").lower() in ("add", "upsert")
                    for o in more
                ):
                    session.last_progress_turn = turn_no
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
            # tool-call markup that sat inside a stripped <graph> block is
            # judged on the raw reply, so it is re-asked like any other
            # malformed call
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
            # Request an action or complete answer after a short graph-only
            # continuation.
            prob = "no_action"
        if not prob:
            break
        delivery.append(prob)
        again = await upstream.chat(
            messages
            + [
                {"role": "user", "content": delivery_note(prob, req.max_tokens)}
            ],
            model=None,
            max_tokens=upstream_max,
            temperature=req.temperature,
            stop=req.stop or None,
            extra=_gen_extra(req),
            tools=req.oai_tools or None,
            tool_choice=req.tool_choice,
        )
        g_more = _graph_call_ops(session, again, _declared(req), seen)
        a_text = again.text or ""
        more = (
            no_delete(
                _take_folds(
                    session,
                    _split_reviews(_fresh_ops(seen, parse_graph_ops(a_text)))[
                        0
                    ],
                )
            )
            + g_more
        )
        if more:
            errors += session.graph.apply(more, session.n_turns)
            seen.update(_op_sig(o) for o in more)
            session.last_errors = errors
            ops = ops + more
            session.last_graph_change_turn = turn_no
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
    if capped:  # the harness's max_tokens, on what it receives only
        delivery.append("capped")
        clean = capped_text
        reply.tool_calls = capped_calls
        if isinstance(reply.raw, dict) and reply.raw.get("choices"):
            ch = reply.raw["choices"][0]
            m0 = ch.setdefault("message", {})
            if capped_calls:
                m0["tool_calls"] = capped_calls
            else:
                m0.pop("tool_calls", None)
            ch["finish_reason"] = "length"
    if text != clean or graph_only != text:
        if graph_only != text:
            original = graph_only.rstrip() + "\n\n" + clean
        elif capped:
            # the model's history must hold what the harness received (the
            # capped text), with the graph block it wrote -- not the uncut reply
            g = graph_block_text(text)
            original = (g + "\n\n" + clean) if g else None
        else:
            original = text
        # never keyed by "" (a reply with no text is keyed by its tool calls;
        # with neither, nothing is stored), and a runaway reply is not put back
        # in history
        key = originals_key(clean, reply.tool_calls)
        if original is not None and key and len(original) <= ORIGINAL_MAX_CHARS:
            session.originals[key] = original

    commit = commit_from_upstream_calls(reply)
    commit = Commit(text=clean, calls=commit.calls)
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
