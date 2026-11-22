"""ASGI endpoints for proxied chat completions and messages."""

from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .adapters import (
    build_anthropic_response,
    build_openai_response,
    parse_anthropic_request,
    parse_openai_request,
)
from .checkpoint import SessionCheckpoint
from .disconnect import CancelOnDisconnect
from .pipeline import _version, passthrough_openai, run_turn
from .ptypes import MODES, Mode, ProxyRequest, pick_mode
from .record import Recorder
from .rewrite import DEFAULT_BUDGET
from .session import SessionStore
from .settings import initialize_settings, use_settings
from .sse import anthropic_stream, assemble_sse, openai_stream
from .upstream import UpstreamError, make_upstream


def _openai_stream(payload: dict):
    """Keep legacy framing while sharing the OpenAI encoder."""
    return openai_stream(payload, legacy=True)


def _anthropic_stream(payload: dict):
    """Keep legacy framing while sharing the Anthropic encoder."""
    return anthropic_stream(payload, legacy=True)


@asynccontextmanager
async def _lifespan(instance: FastAPI) -> AsyncIterator[None]:
    """Own the shared checkpoint and upstream for this ASGI lifespan."""
    checkpoint = SessionCheckpoint(STORE, {}, _SESS_FILE)
    instance.state.checkpoint = checkpoint
    try:
        await checkpoint.start()
        yield
    finally:
        try:
            await checkpoint.stop()
        finally:
            await UPSTREAM.aclose()


app = FastAPI(title="TreeFlow proxy", lifespan=_lifespan)
app.state.context_settings = initialize_settings(os.environ)


@app.middleware("http")
async def context_policy(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Bind the launch policy to each request, including streaming tasks."""
    with use_settings(request.app.state.context_settings):
        return await call_next(request)


app.add_middleware(
    CancelOnDisconnect
)  # a harness that hung up frees its upstream slot


AUDIT_DIR = os.environ.get("TREEFLOW_AUDIT_DIR", "")
_AUDIT_N = {"n": 0}


def _audit(
    wire: str,
    incoming: dict,
    result,
    outgoing,
    error: str | None = None,
    upstream_requests: list | None = None,
) -> None:
    if not AUDIT_DIR:
        return
    os.makedirs(AUDIT_DIR, exist_ok=True)
    _AUDIT_N["n"] += 1
    rec = {
        "seq": _AUDIT_N["n"],
        "ts": time.time(),
        "wire": wire,
        "mode": getattr(result, "mode", None),
        "session_id": getattr(result, "session_id", None),
        "session_match": getattr(result, "session_match", None),
        "harness_request": incoming,
        "upstream_requests": upstream_requests
        if upstream_requests is not None
        else [r for r in getattr(result, "upstream_bodies", []) if r],
        "upstream_replies": getattr(result, "upstream_raws", []),
        "harness_response": outgoing,
        "error": error,
    }
    with open(
        os.path.join(AUDIT_DIR, "audit.jsonl"), "a", encoding="utf-8"
    ) as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


STORE = SessionStore()

_SESS_FILE = os.environ.get("TREEFLOW_SESSION_FILE") or (
    os.environ["TREEFLOW_TRACE"] + ".sessions.pkl"
    if os.environ.get("TREEFLOW_TRACE")
    else ""
)


RECORDER = Recorder()
UPSTREAM = make_upstream()
BUDGET = int(os.environ.get("TREEFLOW_BUDGET", DEFAULT_BUDGET))
DEFAULT_MODE: Mode = os.environ.get("TREEFLOW_MODE", "treeflow2")  # type: ignore[assignment]


def _pick_mode(model: str, header: str | None) -> tuple[str, Mode]:
    """Select mode from model suffix, header, then launch defaults."""
    return pick_mode(model, header, DEFAULT_MODE)


def _prepare(
    req: ProxyRequest,
    header_mode: str | None,
    session_hint: str | None,
    episode: str | None = None,
) -> ProxyRequest:
    req.model, req.mode = _pick_mode(req.model, header_mode)
    req.session_key_hint = session_hint
    req.episode_key = episode
    return req


# ------------------------------------------------------------------ OpenAI side


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    x_treeflow_mode: str | None = Header(default=None),
    x_treeflow_session: str | None = Header(default=None),
    x_treeflow_episode: str | None = Header(default=None),
    x_session_id: str | None = Header(default=None),
) -> Response:
    """Handle an OpenAI-compatible chat request using the selected mode."""
    body = await request.json()
    # mini-swe-agent (Terminal-Bench harness) names its episode with X-Session-
    # ID.
    req = _prepare(
        parse_openai_request(body),
        x_treeflow_mode,
        x_treeflow_session,
        x_treeflow_episode or x_session_id,
    )
    if req.mode == "passthrough" and hasattr(UPSTREAM, "raw"):
        if body.get("stream"):
            return await _passthrough_stream(req, body)
        try:
            status, data, result = await passthrough_openai(
                req, STORE, UPSTREAM, RECORDER
            )
        except UpstreamError as exc:
            _audit("openai", body, None, None, str(exc))
            return JSONResponse(
                status_code=502,
                content={
                    "error": {"message": str(exc), "type": "upstream_error"}
                },
            )
        _audit(
            "openai",
            body,
            result,
            data,
            None if status == 200 else str(data)[:400],
            upstream_requests=result.upstream_bodies if result else None,
        )
        headers = (
            {
                "X-TreeFlow-Mode": "passthrough",
                "X-TreeFlow-Session": result.session_id,
                "X-TreeFlow-Match": result.session_match,
            }
            if result
            else {}
        )
        # Upstream status and body, unchanged -- including errors, so a harness
        # sees a
        # context-length 400 exactly as it would have seen it directly.
        if isinstance(data, dict):
            return JSONResponse(
                status_code=status, content=data, headers=headers
            )
        return Response(status_code=status, content=str(data), headers=headers)
    try:
        result = await run_turn(req, STORE, UPSTREAM, RECORDER, BUDGET)
    except UpstreamError as exc:
        _audit(
            "openai",
            body,
            None,
            None,
            str(exc),
            [getattr(exc, "request_body", None)],
        )
        return JSONResponse(
            status_code=502,
            content={"error": {"message": str(exc), "type": "upstream_error"}},
        )
    # treeflow3 returns upstream's own response with only the graph block
    # removed, so
    # tool-call ids and argument strings reach the harness exactly as generated.
    payload = (
        result.raw_openai
        if getattr(result, "raw_openai", None)
        else build_openai_response(
            result.commit,
            req,
            result.reply.prompt_tokens,
            result.reply.completion_tokens,
        )
    )
    _audit("openai", body, result, payload)
    headers = {
        "X-TreeFlow-Mode": result.mode,
        "X-TreeFlow-Session": result.session_id,
        "X-TreeFlow-Match": result.session_match,
    }
    if req.stream:
        return StreamingResponse(
            _openai_stream(payload),
            media_type="text/event-stream",
            headers=headers,
        )
    return JSONResponse(content=payload, headers=headers)


async def _passthrough_stream(req: ProxyRequest, body: dict):
    """Relay upstream SSE bytes and assemble deltas for recording.

    The event stream is passed through unchanged, including partial frames.
    """
    up_model = getattr(UPSTREAM, "model", "") or ""
    send = dict(body)
    if up_model and send.get("model") != up_model:
        send["model"] = up_model
    session, match = STORE.resolve(
        req.messages,
        req.mode,
        req.model,
        req.system,
        [t.name for t in req.tools],
        hint=req.session_key_hint,
        episode=req.episode_key,
    )
    session.n_turns += 1

    async def relay():
        chunks = []
        async with UPSTREAM.stream_raw(send) as response:
            async for chunk in response.aiter_bytes():
                chunks.append(chunk)
                yield chunk
        msg = assemble_sse(b"".join(chunks))["message"]
        STORE.register(session, req.messages, msg)
        RECORDER.turn(
            {
                "proxy_version": _version(),
                "ts": time.time(),
                "wire": "openai",
                "mode": "passthrough",
                "session_id": session.session_id,
                "session_match": match,
                "turn": session.n_turns,
                "streamed": True,
            }
        )

    return StreamingResponse(
        relay(),
        media_type="text/event-stream",
        headers={
            "X-TreeFlow-Mode": "passthrough",
            "X-TreeFlow-Session": session.session_id,
            "X-TreeFlow-Match": match,
        },
    )


# --------------------------------------------------------------- Anthropic side


@app.post("/v1/messages")
async def messages(
    request: Request,
    x_treeflow_mode: str | None = Header(default=None),
    x_treeflow_session: str | None = Header(default=None),
    x_treeflow_episode: str | None = Header(default=None),
) -> Response:
    """Handle an Anthropic-compatible message request."""
    body = await request.json()
    req = _prepare(
        parse_anthropic_request(body),
        x_treeflow_mode,
        x_treeflow_session,
        x_treeflow_episode,
    )
    try:
        result = await run_turn(req, STORE, UPSTREAM, RECORDER, BUDGET)
    except UpstreamError as exc:
        _audit(
            "anthropic",
            body,
            None,
            None,
            str(exc),
            [getattr(exc, "request_body", None)],
        )
        return JSONResponse(
            status_code=502,
            content={
                "type": "error",
                "error": {"type": "api_error", "message": str(exc)},
            },
        )
    payload = build_anthropic_response(
        result.commit,
        req,
        result.reply.prompt_tokens,
        result.reply.completion_tokens,
    )
    _audit("anthropic", body, result, payload)
    headers = {
        "X-TreeFlow-Mode": result.mode,
        "X-TreeFlow-Session": result.session_id,
        "X-TreeFlow-Match": result.session_match,
    }
    if req.stream:
        return StreamingResponse(
            _anthropic_stream(payload),
            media_type="text/event-stream",
            headers=headers,
        )
    return JSONResponse(content=payload, headers=headers)


# ------------------------------------------------------------- observability


@app.post("/v1/messages/count_tokens")
async def count_tokens(request: Request) -> dict:
    """Anthropic's token-count endpoint."""
    body = await request.json()
    req = parse_anthropic_request(body)
    chars = len(req.system) + sum(
        len(json.dumps(m, ensure_ascii=False)) for m in req.messages
    )
    chars += sum(
        len(json.dumps(t.schema)) + len(t.description) for t in req.tools
    )
    return {"input_tokens": max(1, chars // 4)}


@app.get("/v1/models")
async def list_models() -> dict:
    """Expose the configured model for clients that probe discovery."""
    base = os.environ.get("TREEFLOW_UPSTREAM_MODEL", "treeflow")
    now = int(time.time())
    ids = [base] + [f"{base}+{m}" for m in MODES]
    return {
        "object": "list",
        "data": [
            {"id": i, "object": "model", "created": now, "owned_by": "treeflow"}
            for i in ids
        ],
    }


@app.get("/treeflow/stats")
async def stats() -> dict:
    """Return proxy counters and session statistics."""
    out = RECORDER.stats()
    out["sessions"] = STORE.summary()
    out["budget_chars"] = BUDGET
    out["default_mode"] = DEFAULT_MODE
    out["upstream"] = type(UPSTREAM).__name__
    return out


@app.get("/treeflow/sessions")
async def sessions() -> dict:
    """List active sessions and their compact runtime summaries."""
    return {
        "sessions": [
            {
                "session_id": s.session_id,
                "mode": s.mode,
                "turns": s.n_turns,
                "ops": s.n_ops_applied,
                "op_errors": s.n_op_errors,
                "fallbacks": s.n_fallbacks,
                "graph": s.graph.stats() if s.graph.order else None,
            }
            for s in STORE.active_sessions()
        ]
    }


@app.get("/treeflow/sessions/{session_id}", response_model=None)
async def session_detail(session_id: str) -> dict | JSONResponse:
    """Return one session with its graph revisions and turn trace."""
    sess = STORE.get(session_id)
    if sess is None:
        return JSONResponse(
            status_code=404, content={"error": "no such session"}
        )
    return {
        "session_id": sess.session_id,
        "mode": sess.mode,
        "turns": sess.n_turns,
        "graph": sess.graph.stats() if sess.graph.order else None,
        "nodes": [
            {
                "id": n.id,
                "type": n.type,
                "v": n.v,
                "status": n.status,
                "removed": n.removed,
                "parents": n.parents,
                "content": n.content[:600],
            }
            for n in sess.graph.nodes.values()
        ],
        "trace": sess.trace,
    }


@app.get("/health")
async def health() -> dict:
    """Report the proxy version and readiness of the upstream client."""
    return {
        "ok": True,
        "upstream": type(UPSTREAM).__name__,
        "default_mode": DEFAULT_MODE,
    }
