"""Flat XML `<commit>ACTION</commit>` ablation turn handler.

Implements the non-native XML baseline (`flat-xml` / `window` modes) where the
gateway rewrites conversation history into a flat prompt, asks the model to
emit ``<commit>ACTION</commit>``, repairs missing or malformed commits, and
translates the committed payload back into the harness's expected tool call or
plain-text ``Action:`` format.
"""

from __future__ import annotations

from ..parse import parse_commit
from .adapters import (
    commit_to_tool_call,
    looks_like_call,
    salvage_native_action,
    strip_protocol,
)
from .delivery import delivery_guard_enabled, delivery_max_retries
from .ptypes import Commit, TurnResult
from .rewrite import ContextRewriter
from .turn_helpers import (
    accumulate_turn_usage,
    generation_extras,
    requires_tool_call,
    split_review_ops,
)
from .turn_record import finalize_turn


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
) -> TurnResult:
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
    upstream_max = req.max_tokens
    reply = await upstream.chat(
        messages,
        model=None,
        max_tokens=upstream_max,
        temperature=req.temperature,
        stop=["</commit>"],
        extra=generation_extras(req),
    )
    # `stop` strings are not returned; put the tag back so the parser sees a
    # closed block. Some servers return a prefix of the stop string instead of
    # nothing, which would otherwise produce "</commit</commit>" and leak markup
    # into the action.
    text = reply.text
    stripped = text.rstrip()
    for prefix_len in range(len("</commit>"), 0, -1):
        if stripped.endswith("</commit>"[:prefix_len]):
            stripped = stripped[: len(stripped) - prefix_len]
            break
    if "<commit>" in stripped and "</commit>" not in stripped:
        text = stripped + "</commit>"

    ops: list[dict] = []
    ops, reviews = split_review_ops(ops)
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
            # harness the whole reply is already parseable; for a tool harness
            # the Action payload is restored like any commit.
            commit_text = (
                strip_protocol(text) if not req.tools else native_action
            )
            salvaged = True
    commit_text = commit_text or ""
    if req.tools and commit_text.strip() and not looks_like_call(commit_text):
        # Tools were declared but the model committed prose: a final answer,
        # which a tool-calling harness receives as plain text.
        commit, err = Commit(text=strip_protocol(commit_text)), ""
        if requires_tool_call():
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
            extra=generation_extras(req),
        )
        repair_text = (
            reply.text
            if "</commit>" in reply.text
            else reply.text + "</commit>"
        )
        repaired_commit = (
            parse_commit(repair_text, strip_markup=False)
            or salvage_native_action(reply.text)
            or strip_protocol(reply.text)
        )
        if req.tools and looks_like_call(repaired_commit):
            commit, err2 = commit_to_tool_call(repaired_commit, req.tools)
        else:
            commit, err2 = Commit(text=strip_protocol(repaired_commit)), ""
        if commit is None:
            commit = Commit(text=strip_protocol(reply.text))
            reason += f"; repair failed: {err2}"

        if (
            delivery_guard_enabled()
            and delivery_max_retries() >= 2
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
                extra=generation_extras(req),
            )
            repair_text = (
                reply.text
                if "</commit>" in reply.text
                else reply.text + "</commit>"
            )
            repaired_commit = (
                parse_commit(repair_text, strip_markup=False)
                or salvage_native_action(reply.text)
                or strip_protocol(reply.text)
            )
            if req.tools and looks_like_call(repaired_commit):
                parsed_call, _ = commit_to_tool_call(repaired_commit, req.tools)
                commit = parsed_call or Commit(
                    text=strip_protocol(repaired_commit)
                )
            else:
                commit = Commit(text=strip_protocol(repaired_commit))
            reason += "; empty after repair: asked again"

    # A plain-text harness parses its own action line ("Action: ..."). Since the
    # template was stripped from the upstream prompt, re-attach the action label
    # so the harness receives the exact format it requested.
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

    if len(raws) > 1:
        accumulate_turn_usage(reply, None, raws)

    result = TurnResult(
        commit=commit,
        reply=reply,
        mode=req.mode,
        session_id=session.session_id,
        session_match=match,
        n_ops=len(ops),
        op_errors=[f"{err.op}:{err.target}:{err.reason}" for err in errors],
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
    finalize_turn(req, store, session, recorder, result, t0)
    return result
