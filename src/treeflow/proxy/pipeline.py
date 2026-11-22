"""Resolve sessions, rewrite context, call upstream, and apply operations."""

from __future__ import annotations

import copy
import gzip
import importlib.util
import json
import logging
import re
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from self_context.resources import resource_root

from ..parse import parse_commit, parse_operations
from . import PROXY_VERSION, native
from .adapters import (
    assistant_message_for_hash,
    commit_from_upstream_calls,
    commit_to_tool_call,
    conversation_from,
    has_mid_system,
    looks_like_call,
    openai_messages_for_passthrough,
    salvage_native_action,
    strip_protocol,
)
from .native import (
    ORIGINAL_MAX_CHARS,
    REPEAT_NOTE,
    REPEAT_NOTE_EARLIER,
    VERIFY_NOTE,
    _units,
    action_name,
    action_signature,
    build_native,
    find_repeat,
    fold_notes,
    graph_block_text,
    long_nodes,
    no_delete,
    originals_key,
    parse_graph_ops,
    split_folds,
    strip_graph_block,
    terminal_actions,
)
from .native import _size as _native_size
from .ptypes import (
    Commit,
    ProxyRequest,
    TurnResult,
    UpstreamReply,
)
from .record import Recorder
from .rewrite import ContextRewriter
from .session import Session, SessionStore
from .settings import DeliverySettings, current_settings
from .upstream import ChatClient, RawChatClient, UpstreamError

_LOGGER = logging.getLogger(__name__)

OPS_TOKEN_ALLOWANCE = 768


_CTX_ERR = re.compile(
    r"maximum context length of (\d+) tokens.*?(\d+) tokens from the input",
    re.DOTALL,
)
DELIVERY_NOTES = {
    "length": (
        "(Runtime note) An earlier attempt at this reply used up its "
        "output budget before producing anything usable. Keep the "
        "reasoning brief and reply with the next action (a tool "
        "call) or the final answer."
    ),
    "malformed": (
        "(Runtime note) An earlier attempt at this reply wrote a "
        "tool call as text instead of calling the tool. Reply again "
        "and call the tool through the tool interface."
    ),
    "empty": (
        "(Runtime note) An earlier attempt at this reply contained "
        "neither a tool call nor an answer. Reply with the next "
        "action (a tool call) or, if the task is complete, the final "
        "answer."
    ),
    "too_long": (
        "(Runtime note) An earlier attempt at this reply was longer "
        "than the {n} tokens allowed. Reply again with the same "
        "substance, more concisely."
    ),
    # Detect short graph-only continuations that lack an action or complete
    # answer.
    "no_action": (
        "(Runtime note) An earlier attempt at this reply updated the "
        "graph but neither called a tool nor gave a final answer. "
        "Reply with the next action (a tool call) or, if the task is "
        "complete, the full final answer."
    ),
}
NO_ACTION_MAX_CHARS = DeliverySettings().no_action_max_chars


def _guard_on() -> bool:
    return current_settings().delivery.enabled


def _guard_tries() -> int:
    return current_settings().delivery.retries


def _upstream_cap() -> int:
    return current_settings().delivery.upstream_max_tokens


# Kept as an injection point for lightweight tests without a model tokenizer.
_TOK = [None]
_TOK_STARTED = False
_TOKENIZERS: dict[str, object] = {}
_TOKENIZERS_LOADING: set[str] = set()


def _tokenizer_path() -> str:
    path = current_settings().delivery.tokenizer_path
    if not path:
        raise ValueError(
            "Set TREEFLOW_TOKENIZER to the local actor tokenizer "
            "directory for delivery token counting."
        )
    return path


def _load_tokenizer(path: str | None = None) -> None:
    """Load one configured tokenizer, retaining estimates if loading fails."""
    path = path or _tokenizer_path()
    try:
        # Optional data dependencies load only when this feature is used.
        # pylint: disable-next=import-outside-toplevel
        from transformers import AutoTokenizer

        _TOKENIZERS[path] = AutoTokenizer.from_pretrained(path)
    # Optional counting, discovery, and trace failures retain their fallback.
    # pylint: disable-next=broad-exception-caught
    except Exception as exc:
        _LOGGER.debug("Tokenizer initialization failed", exc_info=True)
        print(
            "delivery guard: tokenizer unavailable, using a char estimate:",
            repr(exc),
            flush=True,
        )


def _start_tokenizer() -> None:
    """Start loading this request's tokenizer without sharing mutable policy."""
    if _TOK[0] is not None or _TOK_STARTED:
        return
    path = _tokenizer_path()
    if path not in _TOKENIZERS and path not in _TOKENIZERS_LOADING:

        _TOKENIZERS_LOADING.add(path)
        # Threads do not inherit ContextVar state; capture the path explicitly.
        threading.Thread(
            target=_load_tokenizer, args=(path,), daemon=True
        ).start()


def _configured_tokenizer():
    if _TOK[0] is not None:
        return _TOK[0]
    return _TOKENIZERS.get(current_settings().delivery.tokenizer_path)


def _deliverable_tokens(text: str, tool_calls) -> int:
    """Count harness-visible text and tool-call tokens.

    Use the configured tokenizer when loaded; otherwise estimate one token per
    four characters without requiring a model in unit tests.
    """
    _start_tokenizer()
    s = text or ""
    for c in tool_calls or []:
        fn = (c or {}).get("function") or {}
        s += str(fn.get("name") or "") + str(fn.get("arguments") or "")
    tok = _configured_tokenizer()
    if tok is not None:
        try:
            return len(tok.encode(s, add_special_tokens=False))
        # Optional counting, discovery, and trace failures retain their
        # fallback.
        # pylint: disable-next=broad-exception-caught
        except Exception:
            _LOGGER.debug(
                "Tokenizer count failed; using character estimate",
                exc_info=True,
            )
    return len(s) // 4


_CALL_MARKUP = re.compile(
    r"</?tool_call>|<parameter=|<function=|</function>|</parameter>"
)


def delivery_problem(
    finish: str | None,
    text: str,
    tool_calls: list[dict] | None,
    max_tokens: int | None,
    has_tools: bool = False,
) -> str | None:
    """Classify an unusable harness reply before considering a repair."""
    # The public argument is retained; cap_delivery enforces this limit.
    del max_tokens
    if finish == "length":
        return "length"
    if not (text or "").strip() and not tool_calls:
        return "empty"
    # Detect tool-call markup returned as text when tools were offered.
    if has_tools and not tool_calls and _CALL_MARKUP.search(text or ""):
        return "malformed"
    return None


def _cut_text(text: str, n: int) -> str:
    tok = _configured_tokenizer()
    if tok is not None:
        try:
            return tok.decode(tok.encode(text, add_special_tokens=False)[:n])
        # Optional counting, discovery, and trace failures retain their
        # fallback.
        # pylint: disable-next=broad-exception-caught
        except Exception:
            _LOGGER.debug(
                "Tokenizer truncation failed; using character estimate",
                exc_info=True,
            )
    return text[: n * 4]


def cap_delivery(
    text: str, tool_calls: list[dict] | None, max_tokens: int | None
) -> tuple[str, list[dict], bool]:
    """Cap harness-visible content without splitting a tool call.

    Returns:
        Delivered text, complete tool calls, and whether a cap was applied.
    """
    calls = list(tool_calls or [])
    if (
        not (_guard_on() and max_tokens)
        or _deliverable_tokens(text, calls) <= max_tokens
    ):
        return text, calls, False
    used = _deliverable_tokens(text, None)
    if used >= max_tokens:
        return _cut_text(text or "", max_tokens), [], True
    keep = []
    for c in calls:
        n = _deliverable_tokens("", [c])
        if used + n > max_tokens:
            break
        keep.append(c)
        used += n
    return text, keep, True


def cap_message(msg: dict, choice: dict, max_tokens: int | None) -> bool:
    """Apply delivery caps to an OpenAI response message in place."""
    text, calls, capped = cap_delivery(
        msg.get("content") or "", msg.get("tool_calls"), max_tokens
    )
    if capped:
        msg["content"] = text if (text or not calls) else None
        if calls:
            msg["tool_calls"] = calls
        else:
            msg.pop("tool_calls", None)
        choice["finish_reason"] = "length"
    return capped


def delivery_note(problem: str, max_tokens: int | None) -> str:
    """Format the matching repair instruction without altering its template."""
    return DELIVERY_NOTES[problem].format(n=max_tokens or "")


async def guarded_chat(
    upstream: ChatClient, messages: list[dict], req: ProxyRequest, **kw: Any
) -> tuple[UpstreamReply, list[str]]:
    """Call upstream and repair unusable replies within the retry policy."""
    reply = await upstream.chat(messages, **kw)
    probs: list[str] = []
    while _guard_on() and len(probs) < _guard_tries():
        p = delivery_problem(
            reply.finish_reason,
            reply.text or "",
            reply.tool_calls,
            req.max_tokens,
            has_tools=bool(kw.get("tools")),
        )
        if not p:
            break
        probs.append(p)
        reply = await upstream.chat(
            messages
            + [{"role": "user", "content": delivery_note(p, req.max_tokens)}],
            **kw,
        )
    return reply, probs


def ctx_room(exc_text: str) -> int | None:
    """Extract output-token room from a provider context-length error."""
    m = _CTX_ERR.search(exc_text or "")
    return (int(m.group(1)) - int(m.group(2)) - 64) if m else None


# Forward the harness sampling settings when rebuilding messages.
_GEN_KEYS = (
    "chat_template_kwargs",
    "top_p",
    "top_k",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "min_p",
    "parallel_tool_calls",
)


def _gen_extra(req: ProxyRequest) -> dict:
    return {
        k: v for k, v in (req.passthrough_extra or {}).items() if k in _GEN_KEYS
    }


def _split_reviews(ops: list[dict]) -> tuple[list[dict], set[int]]:
    """Separate `op="review"` from graph mutations."""
    graph_ops, pinned = [], set()
    for op in ops:
        if (op.get("op") or "").lower() != "review":
            graph_ops.append(op)
            continue
        raw = (
            op.get("ref")
            or op.get("step")
            or op.get("target")
            or op.get("id")
            or ""
        )
        for token in re.findall(r"\d+", str(raw)):
            pinned.add(int(token))
    return graph_ops, pinned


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

    # -------------------------------------------------------------- treeflow3
    if req.mode == "treeflow3":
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

    # --------------------------------------------------------------- treeflow
    if req.mode == "treeflow2" and not session.graph.order:
        session.graph.add(
            "g", conv.goal or "(no task text)", turn=0, type="goal"
        )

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
    upstream_max = (
        (req.max_tokens + OPS_TOKEN_ALLOWANCE)
        if (req.max_tokens and req.mode == "treeflow2")
        else req.max_tokens
    )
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

    ops = parse_operations(text) if req.mode == "treeflow2" else []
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


def _account_all_calls(reply, raw: dict | None, raws: list) -> None:
    """Accumulate usage from every upstream call in this turn."""
    p = sum(
        int(((r or {}).get("usage") or {}).get("prompt_tokens") or 0)
        for r in raws
    )
    c = sum(
        int(((r or {}).get("usage") or {}).get("completion_tokens") or 0)
        for r in raws
    )
    if not p:
        return
    reply.prompt_tokens, reply.completion_tokens = p, c
    if raw is not None:
        u = dict(raw.get("usage") or {})
        u.update(prompt_tokens=p, completion_tokens=c, total_tokens=p + c)
        u.pop("prompt_tokens_details", None)
        raw["usage"] = u


def _load_sla():
    """Load the configured SLA adapter module."""
    directory = current_settings().runtime.baseline_directory
    if not directory:

        directory = str(resource_root() / "baselines" / "sla")
    path = Path(directory) / "sla_adapter.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"SLA adapter not found at {path}; set "
            f"SLA_BASELINE_DIR to its directory."
        )
    spec = importlib.util.spec_from_file_location("sla_adapter", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load SLA adapter from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SLA_BY_DIRECTORY: dict[str, object] = {}


async def _sla_turn(
    req, session, match, upstream, store, recorder, t0, bodies, raws
):
    """Run a stateless SLA advisor and worker over harness history."""
    directory = current_settings().runtime.baseline_directory
    if directory not in _SLA_BY_DIRECTORY:
        _SLA_BY_DIRECTORY[directory] = _load_sla()
    adapter = _SLA_BY_DIRECTORY[directory]

    base = openai_messages_for_passthrough(req)
    head, turns = _units(base)
    first = 1 if turns and turns[0][0].get("role") == "assistant" else 0
    done = sum(1 for t in turns if t and t[0].get("role") == "assistant")
    if (
        session.sla_plan is None
        or done - session.sla_epoch_trials >= adapter.TRIALS_PER_EPOCH
    ):
        task = (
            next(
                (m.get("content") for m in head if m.get("role") == "user"), ""
            )
            or ""
        )
        adv = await upstream.chat(
            adapter.advisor_messages(
                task if isinstance(task, str) else str(task),
                turns,
                first,
                session.sla_regimes,
                (session.sla_plan or {}).get("state", ""),
            ),
            model=None,
            max_tokens=1500,
            temperature=req.temperature,
            extra=_gen_extra(req),
        )
        session.n_advisor_calls += 1
        session.sla_plan = adapter.parse_advisor(adv.text or "")
        session.sla_epoch_turn_idx, session.sla_epoch_trials = len(turns), done
    session.sla_regimes[done + 1] = session.sla_plan.get("regime", "unassigned")
    messages = adapter.worker_messages(
        head, turns, session.sla_epoch_turn_idx, session.sla_plan
    )
    reply, probs = await guarded_chat(
        upstream,
        messages,
        req,
        model=None,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        stop=req.stop or None,
        extra=_gen_extra(req),
        tools=req.oai_tools or None,
        tool_choice=req.tool_choice,
    )
    if isinstance(reply.raw, dict) and reply.raw.get("choices"):
        ch = reply.raw["choices"][0]
        if cap_message(ch.setdefault("message", {}), ch, req.max_tokens):
            probs.append("capped")
            m0 = ch["message"]
            reply.text, reply.tool_calls = (
                m0.get("content") or "",
                list(m0.get("tool_calls") or []),
            )
    raw = copy.deepcopy(reply.raw) if isinstance(reply.raw, dict) else None
    _account_all_calls(reply, raw, raws)
    result = TurnResult(
        commit=commit_from_upstream_calls(reply),
        reply=reply,
        mode=req.mode,
        session_id=session.session_id,
        session_match=match,
        n_ops=0,
        rewritten_messages=messages,
    )
    result.delivery = probs
    result.raw_openai = raw
    result.upstream_bodies, result.upstream_raws = bodies, raws
    _finish(req, store, session, recorder, result, t0)
    return result


# An explicit override remains useful for tests; discovery is cached by
# endpoint.
_WINDOW = None
_MODEL_WINDOWS: dict[str, int] = {}


def _model_window() -> int:
    """Return the configured context window or discover it per upstream URL."""
    runtime = current_settings().runtime
    if runtime.model_window:
        return runtime.model_window
    if _WINDOW is not None:
        return _WINDOW
    base_url = runtime.upstream_url.rstrip("/")
    if base_url not in _MODEL_WINDOWS:
        try:

            response = httpx.get(
                base_url + "/models", timeout=20, trust_env=False
            ).json()
            model = (response.get("data") or [{}])[0]
            _MODEL_WINDOWS[base_url] = int(model.get("max_model_len") or 0)
        # Optional counting, discovery, and trace failures retain their
        # fallback.
        # pylint: disable-next=broad-exception-caught
        except Exception:
            _LOGGER.debug(
                "Model context-window discovery failed", exc_info=True
            )
            _MODEL_WINDOWS[base_url] = 0
    return _MODEL_WINDOWS[base_url]


def _take_folds(session: Session, ops: list[dict]) -> list[dict]:
    """Apply permitted history operations and return permitted graph updates."""
    graph_ops, fold, unfold = split_folds(ops)
    if current_settings().folding_enabled:
        session.fold_notes.update(fold_notes(ops))
        session.folded = (session.folded | fold) - unfold
        session.n_folds = getattr(session, "n_folds", 0) + len(fold)
    return graph_ops if current_settings().graph_enabled else []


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
    # Ignore nonadjacent repeats unless TREEFLOW_REPEAT_EARLIER is enabled.
    if k and not adjacent and not current_settings().repeat_earlier_actions:
        k = 0  # TREEFLOW_REPEAT_EARLIER enables nonadjacent repeat checks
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


def _require_tool_call() -> bool:
    """Whether each delivered turn must contain a native tool call."""
    return current_settings().delivery.require_tool_call


def _trace_text(m: dict) -> str:
    """Render message text and calls, retaining long heads and tails."""
    c = m.get("content")
    if not isinstance(c, str):
        c = json.dumps(c, ensure_ascii=False) if c else ""
    if m.get("tool_calls"):
        c += ("\n" if c else "") + json.dumps(
            m["tool_calls"], ensure_ascii=False
        )
    return c if len(c) <= 8000 else c[:3000] + "\n[...]\n" + c[-5000:]


def _graph_call_ops(session, reply, declared=(), seen=None) -> list[dict]:
    """Extract graph tool operations not already applied this turn."""
    calls = _take_graph_calls(reply, declared)
    if not calls:
        return []
    session.n_graph_tool_calls = getattr(
        session, "n_graph_tool_calls", 0
    ) + len(calls)
    ops = [o for c in calls for o in parse_operations(c)]
    if seen is not None:
        ops = _fresh_ops(seen, ops)
    return no_delete(_take_folds(session, _split_reviews(ops)[0]))


def _fresh_ops(seen: set, ops: list[dict]) -> list[dict]:
    """Return operations not yet applied in this turn."""
    return [o for o in ops if _op_sig(o) not in seen]


_GRAPH_TOOL_NAMES = {"graph", "node", "fold", "unfold"}
_EXAMPLE_SIGS: dict[bool, set[tuple]] = {}


def _op_sig(o: dict) -> tuple:
    return tuple(sorted((str(k), str(v)) for k, v in (o or {}).items()))


def _example_sigs() -> set[tuple]:
    """Collect examples from prompt values, independent of source formatting."""
    graph_enabled = current_settings().graph_enabled
    if graph_enabled not in _EXAMPLE_SIGS:
        templates = (
            native.NATIVE_PROTOCOL,
            native.V103_PROTOCOL,
            native.V104_EXAMPLE_OLD,
            native.V104_EXAMPLE_NEW,
            native.V106_EXAMPLE,
            native.V106_REMOVE_NEW,
            native.FOLD_NOTE_RULE,
        )
        if not graph_enabled:
            templates += (native.FOLD_ONLY_PROTOCOL,)
        signatures = set()
        for template in templates:
            for tag in re.findall(
                r"<node\b[^>]*/>|<node\b[^>]*>[^<]*</node>", template
            ):
                for operation in parse_operations("<graph>" + tag + "</graph>"):
                    signatures.add(_op_sig(operation))
        _EXAMPLE_SIGS[graph_enabled] = signatures
    return _EXAMPLE_SIGS[graph_enabled]


def _declared(req) -> set:
    return {t.name for t in (getattr(req, "tools", None) or [])}


def _render_graph_arguments(value, operation: str | None) -> list[str]:
    """Render graph-call JSON using explicit call-local state."""
    texts: list[str] = []

    def walk(v):
        if isinstance(v, str):
            texts.append(v)
        elif isinstance(v, dict):
            if (
                "op" in v or operation
            ):  # a node given as fields: render it as the protocol tag
                v = dict(v)
                if operation and "op" not in v:
                    v["op"] = operation

                body_text = (
                    v.get("text")
                    if v.get("text") is not None
                    else v.get("content", "")
                )
                texts.append(
                    "<node "
                    + " ".join(
                        f'{k}="{str(x).replace(chr(34), chr(39))}"'
                        for k, x in v.items()
                        if k not in ("text", "content")
                    )
                    + ">"
                    + str(body_text or "")
                    + "</node>"
                )
            else:
                for x in v.values():
                    walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(value)
    return texts


def _take_graph_calls(reply, declared=()) -> list[str]:
    """Consume graph tool calls and render their operation arguments."""
    calls = list(getattr(reply, "tool_calls", None) or [])
    keep, taken = [], []
    for c in calls:
        fn = (c or {}).get("function") or {}
        name = (fn.get("name") or "").strip()
        # the model may put the whole tag in the name -- 'node op="add" id=
        # "f1" ...', '<node', 'graph ...' -- so match on the name's first word
        # too
        head = (name.lstrip("<").split() or [""])[0].rstrip("/>").lower()
        if not (
            name.lower() == "graph"
            or (
                name not in declared
                and (
                    name.lower() in _GRAPH_TOOL_NAMES
                    or head in _GRAPH_TOOL_NAMES
                )
            )
        ):
            keep.append(c)
            continue
        op_name = name.lower() if name.lower() in ("fold", "unfold") else None
        tag = name.lstrip("<").rstrip(">").rstrip("/").strip()
        name_attrs = (
            tag[len(head) :].strip()
            if name.lower() not in _GRAPH_TOOL_NAMES
            else ""
        )
        args = fn.get("arguments")
        try:
            obj = json.loads(args) if isinstance(args, str) else (args or {})
        except (TypeError, ValueError):
            obj = args or ""
        texts: list[str] = []
        if (
            name_attrs
            and head != "graph"
            and not (isinstance(obj, dict) and "op" in obj)
        ):
            # The node itself may be encoded in the attempted tool name.
            if head in ("fold", "unfold") and "op=" not in name_attrs:
                name_attrs = f'op="{head}" ' + name_attrs
            body_text = ""
            if isinstance(obj, dict):
                body_text = (
                    obj.get("text")
                    if obj.get("text") is not None
                    else obj.get("content", "")
                )
            texts.append(
                f"<node {name_attrs}>{body_text}</node>"
                if isinstance(body_text, str) and body_text
                else f"<node {name_attrs}/>"
            )
        texts.extend(_render_graph_arguments(obj, op_name))
        body = "\n".join(t for t in texts if t)
        taken.append(body if "<graph" in body else f"<graph>\n{body}\n</graph>")
    if taken:
        reply.tool_calls = keep
        raw = getattr(reply, "raw", None)
        if isinstance(raw, dict) and raw.get("choices"):
            msg = raw["choices"][0].setdefault("message", {})
            if keep:
                msg["tool_calls"] = keep
            else:
                msg.pop("tool_calls", None)
                raw["choices"][0]["finish_reason"] = "stop"
    return taken


def _version() -> str:

    return PROXY_VERSION


def _finish(
    req: ProxyRequest,
    store: SessionStore,
    session: Session,
    recorder: Recorder,
    result: TurnResult,
    t0: float,
    assistant_override: dict | None = None,
) -> None:
    # The assistant turn is registered exactly as the harness will store it. For
    # verbatim passthrough that is the upstream message itself, raw argument
    # strings
    # and all; re-serialising it would hash differently from what comes back.
    store.register(
        session,
        req.messages,
        assistant_override
        or assistant_message_for_hash(result.commit, req.wire),
    )

    row = {
        "proxy_version": PROXY_VERSION,
        "ts": time.time(),
        "latency_s": round(time.time() - t0, 3),
        "wire": req.wire,
        "mode": result.mode,
        "model": req.model,
        "session_id": result.session_id,
        "session_match": result.session_match,
        "turn": session.n_turns,
        "n_messages_in": len(req.messages),
        "n_tools": len(req.tools),
        "n_steps": len(session.conversation.steps)
        if session.conversation
        else 0,
        "n_dropped": result.n_dropped,
        "n_reviewed": result.n_reviewed,
        "harness_format_lines_removed": result.n_format_removed,
        "harness_format_removed_text": [x[:80] for x in result.format_removed],
        "n_reviews_requested": len(session.pinned_steps),
        "n_ops": result.n_ops,
        # Count any graph block as protocol engagement, including empty blocks.
        "protocol_engaged": (
            "<graph" in (result.reply.text or "")
            or "<graph" in (result.reply.reasoning or "")
            or "<operations" in (result.reply.text or "")
        ),
        "op_errors": result.op_errors,
        "graph": result.graph_stats,
        "fell_back": result.fell_back,
        "body_edits": getattr(result, "body_edits", []),
        "delivery_retries": getattr(result, "delivery", []),  # delivery guard
        "fallback_reason": result.fallback_reason,
        "salvaged": getattr(result, "salvaged", False),
        # Count delivered action tokens separately from graph-operation tokens.
        "commit_chars": len(result.commit.text or ""),
        "reply_chars": len(result.reply.text or ""),
        "finish_reason": result.reply.finish_reason,
        "discarded_reply": result.discarded_reply[:4000],
        "discarded_finish": result.discarded_finish,
        # Track reasoning output separately from protocol text found only in
        # reasoning.
        "reasoning_present": bool(result.reply.reasoning),
        "reasoning_leak": bool(
            re.search(
                r"<(graph|operations|commit)\b", result.reply.reasoning or ""
            )
        )
        and not re.search(
            r"<(graph|operations|commit)\b", result.reply.text or ""
        ),
        "prompt_tokens": result.reply.prompt_tokens,
        "upstream_calls": len(result.upstream_raws or []),
        "n_verify": session.n_verify,  # pre-submit checks so far
        "n_repeats_blocked": session.n_repeats_blocked,
        "prefix_reuse_chars": (
            getattr(result, "prefix_reuse", None) or (None, None)
        )[0],
        "request_chars": (
            getattr(result, "prefix_reuse", None) or (None, None)
        )[1],
        "completion_tokens": result.reply.completion_tokens,
        "commit": result.commit.text[:2000],
        "tool_name": ",".join(n for n, _ in result.commit.all_calls) or None,
        "upstream_reply": result.reply.text[:4000],
        "rewritten": [
            {"role": m.get("role"), "content": _trace_text(m)}
            for m in (result.rewritten_messages or [])
        ],
    }
    session.trace.append(
        {
            k: row[k]
            for k in (
                "turn",
                "n_ops",
                "n_dropped",
                "fell_back",
                "commit",
                "tool_name",
                "session_match",
            )
        }
    )
    recorder.turn(row)
    _full_record(req, session, result, row)


_FULL_LOCK = threading.Lock()


def _full_record(
    req: ProxyRequest, session: Session, result: TurnResult, row: dict
) -> None:
    """Append request deltas, upstream exchanges, and graph state."""
    path = current_settings().runtime.full_trace_path
    if not path:
        return
    try:

        n0 = getattr(session, "_full_n_in", 0)
        msgs = list(req.messages or [])
        g = getattr(session, "graph", None)
        nodes = None
        if g is not None and getattr(g, "nodes", None) is not None:
            nodes = {
                nid: {
                    "type": n.type,
                    "parents": list(n.parents),
                    "content": n.content,
                    "status": n.status,
                    "removed": n.removed,
                    "v": n.v,
                    "attrs": dict(n.attrs),
                }
                for nid, n in g.nodes.items()
            }
        rec = {
            "ts": row.get("ts"),
            "session_id": row.get("session_id"),
            "turn": row.get("turn"),
            "mode": row.get("mode"),
            "model": row.get("model"),
            "n_messages_in": len(msgs),
            "request_in_new": msgs[n0:] if n0 <= len(msgs) else msgs,
            "upstream_bodies": getattr(result, "upstream_bodies", None),
            "upstream_raws": getattr(result, "upstream_raws", None),
            "commit": result.commit.text if result.commit else None,
            "commit_calls": [
                list(c)
                for c in (result.commit.all_calls if result.commit else [])
            ],
            "n_ops": result.n_ops,
            "op_errors": result.op_errors,
            "graph_stats": result.graph_stats,
            "graph_nodes": nodes,
            "folded": sorted(getattr(session, "folded", set()) or []),
        }
        line = (json.dumps(rec, ensure_ascii=False, default=str) + "\n").encode(
            "utf-8"
        )
        with _FULL_LOCK, gzip.open(path, "ab") as fh:
            fh.write(line)
        # Keep the existing snapshot field for restored evaluation sessions.
        session._full_n_in = len(msgs)  # pylint: disable=protected-access
    # Optional counting, discovery, and trace failures retain their fallback.
    # pylint: disable-next=broad-exception-caught
    except Exception as exc:
        _LOGGER.debug("Full trace could not be written", exc_info=True)
        try:
            print(f"full trace write failed: {exc!r}", flush=True)
        # Optional counting, discovery, and trace failures retain their
        # fallback.
        # pylint: disable-next=broad-exception-caught
        except Exception:
            _LOGGER.debug("Full trace diagnostic failed", exc_info=True)
