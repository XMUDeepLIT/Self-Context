"""Dispatch: extracted engine implementation."""

from __future__ import annotations

from ..parse import parse_commit
from .adapters import (
    commit_to_tool_call,
    looks_like_call,
    salvage_native_action,
    strip_protocol,
)
from .delivery import _guard_on, _guard_tries
from .ptypes import Commit, TurnResult
from .rewrite import ContextRewriter
from .turn_helpers import _gen_extra, _require_tool_call, _split_reviews
from .turn_record import _finish


async def xml_turn(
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
):
    """Run the flat XML action/repair path without native graph operations."""
    rewriter = ContextRewriter(req.mode, budget=budget)
    pinned = set(session.pinned_steps)
    session.pinned_steps = set()  # a review lasts one turn
    messages = rewriter.build(
        conv,
        session.graph,
        session.n_turns,
        req.tools,
        session.last_errors,
        pinned,
    )
    # Reserve output room for graph operations in addition to the harness action
    # budget.
    upstream_max = req.max_tokens
    reply = await upstream.chat(
        messages,
        model=None,
        max_tokens=upstream_max,
        temperature=req.temperature,
        stop=["</commit>"],
        extra=_gen_extra(req),
    )
    # `stop` strings are not returned; put the tag back so the parser sees a
    # closed
    # block. Some servers return a PREFIX of the stop string instead of nothing,
    # which
    # would otherwise produce "</commit</commit>" and leak markup into the
    # action.
    text = reply.text
    stripped = text.rstrip()
    for n in range(len("</commit>"), 0, -1):
        if stripped.endswith("</commit>"[:n]):
            stripped = stripped[: len(stripped) - n]
            break
    if "<commit>" in stripped and "</commit>" not in stripped:
        text = stripped + "</commit>"

    ops = []
    ops, reviews = _split_reviews(ops)
    if reviews:
        session.pinned_steps = reviews
        session.n_reviews += len(reviews)
    errors = session.graph.apply(ops, session.n_turns) if ops else []
    session.last_errors = errors
    session.n_ops_applied += len(ops)
    session.n_op_errors += len(errors)
    session.n_graph_shed += rewriter.n_graph_shed

    commit_text = parse_commit(text, strip_markup=False)
    salvaged = False
    if commit_text is None:
        native_action = salvage_native_action(text)
        if native_action is not None:
            # The model answered in the harness's format. For a plain-text
            # harness the
            # whole reply is already something it can parse; for a tool harness
            # the
            # Action payload is restored like any commit.
            commit_text = (
                strip_protocol(text) if not req.tools else native_action
            )
            salvaged = True
    commit_text = commit_text or ""
    if req.tools and commit_text.strip() and not looks_like_call(commit_text):
        # Tools were declared but the model committed prose: a final answer,
        # which a
        # tool-calling harness receives as plain text (stop_reason end_turn).
        commit, err = Commit(text=strip_protocol(commit_text)), ""
        if _require_tool_call():
            err = "prose_commit"
    elif req.tools:
        commit, err = commit_to_tool_call(commit_text, req.tools)
    else:
        commit, err = Commit(text=commit_text), ""
    if not err and (
        commit is None or (not commit.text.strip() and not commit.is_tool_call)
    ):
        err = (
            "truncated"
            if reply.finish_reason == "length"
            else "no_commit_block"
        )

    fell_back, reason = False, ""
    discarded, discarded_finish = "", ""
    if err or commit is None:
        fell_back, reason = True, err or "no_commit_block"
        discarded, discarded_finish = reply.text, reply.finish_reason
        session.n_fallbacks += 1
        note = (
            f"That reply could not be used ({reason}). "
            "Reply again with only <commit>ACTION</commit>."
        )
        if reason == "prose_commit":
            note = (
                "That reply could not be used: this environment "
                "needs an action (a tool call) in every reply, "
                "including when you are done -- finish by running "
                "the submission command described in the "
                "instructions. Reply again with only "
                "<commit>ACTION</commit>."
            )
        repair = messages + [
            {"role": "assistant", "content": reply.text},
            {"role": "user", "content": note},
        ]
        reply = await upstream.chat(
            repair,
            model=None,
            max_tokens=upstream_max,
            temperature=req.temperature,
            stop=["</commit>"],
            extra=_gen_extra(req),
        )
        rtext = (
            reply.text
            if "</commit>" in reply.text
            else reply.text + "</commit>"
        )
        ctext = (
            parse_commit(rtext, strip_markup=False)
            or salvage_native_action(reply.text)
            or strip_protocol(reply.text)
        )
        if req.tools and looks_like_call(ctext):
            commit, err2 = commit_to_tool_call(ctext, req.tools)
        else:
            commit, err2 = Commit(text=strip_protocol(ctext)), ""
        if commit is None:
            commit = Commit(text=strip_protocol(reply.text))
            reason += f"; repair failed: {err2}"

        if (
            _guard_on()
            and _guard_tries() >= 2
            and not commit.text.strip()
            and not commit.is_tool_call
        ):
            reply = await upstream.chat(
                repair
                + [
                    {"role": "assistant", "content": reply.text},
                    {
                        "role": "user",
                        "content": (
                            "That reply was empty. Reply again with only "
                            "<commit>ACTION</commit>."
                        ),
                    },
                ],
                model=None,
                max_tokens=upstream_max,
                temperature=req.temperature,
                stop=["</commit>"],
                extra=_gen_extra(req),
            )
            rtext = (
                reply.text
                if "</commit>" in reply.text
                else reply.text + "</commit>"
            )
            ctext = (
                parse_commit(rtext, strip_markup=False)
                or salvage_native_action(reply.text)
                or strip_protocol(reply.text)
            )
            if req.tools and looks_like_call(ctext):
                c3, _ = commit_to_tool_call(ctext, req.tools)
                commit = c3 or Commit(text=strip_protocol(ctext))
            else:
                commit = Commit(text=strip_protocol(ctext))
            reason += "; empty after repair: asked again"

    # A plain-text harness parses its own action line ("Action: ..."). The
    # template
    # was removed from the upstream prompt, so the reply is put back into it
    # here:
    # the harness gets the shape it asked for, whatever the upstream model
    # wrote.
    if (
        not req.tools
        and not commit.is_tool_call
        and rewriter.action_label
        and commit.text.strip()
        and not salvaged
    ):
        label = rewriter.action_label
        body = commit.text.strip()
        if not body.lower().startswith(label.lower() + ":"):
            commit = Commit(text=f"{label}: {body}")

    result = TurnResult(
        commit=commit,
        reply=reply,
        mode=req.mode,
        session_id=session.session_id,
        session_match=match,
        n_ops=len(ops),
        op_errors=[f"{e.op}:{e.target}:{e.reason}" for e in errors],
        graph_stats=session.graph.stats() if session.graph.order else None,
        n_dropped=rewriter.n_dropped,
        n_reviewed=rewriter.n_reviewed,
        n_format_removed=rewriter.n_format_removed,
        format_removed=rewriter.format_removed,
        fell_back=fell_back,
        fallback_reason=reason,
        rewritten_messages=messages,
        discarded_reply=discarded,
        discarded_finish=discarded_finish,
        salvaged=salvaged,
    )
    result.upstream_bodies, result.upstream_raws = bodies, raws
    _finish(req, store, session, recorder, result, t0)
    return result
