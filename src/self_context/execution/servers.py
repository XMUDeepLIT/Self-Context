"""Run model transport and native context-policy services."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import sys
from collections.abc import AsyncIterator
from pathlib import Path

from ..network import Listener
from . import listeners, security


def policy_server(
    source: Path,
    benchmark: str,
    method: str,
    output: Path,
    port: int,
    host: str = "0.0.0.0",
) -> None:
    """Serve a NativeSession through the model API."""
    # Load HTTP dependencies only inside the launched service process.
    # pylint: disable=import-outside-toplevel
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, StreamingResponse
    # pylint: enable=import-outside-toplevel

    globals()["Request"] = Request
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location(
        "_self_context_native_policy", source
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    os.environ["NB_METHOD"] = method
    output.mkdir(parents=True, exist_ok=False)
    sessions = {}
    lock = asyncio.Lock()
    app = FastAPI()
    listener = Listener(port, host)

    @app.get("/health")
    async def health():
        """Report that the run-owned transport listener is ready."""
        return {"status": "ok", "method": method}

    @app.post("/v1/chat/completions")
    async def completion(request: Request):
        """Dispatch one native-policy request within its explicit session."""
        if not security.authorized(request.headers, listener):
            return JSONResponse(
                {"error": "Invalid gateway credentials"}, status_code=401
            )
        body = await request.json()
        sid = request.headers.get("x-session-id")
        if not sid or not re.fullmatch("[A-Za-z0-9_.:@-]{1,256}", sid):
            return JSONResponse(
                {"error": "An explicit safe X-Session-ID is required"},
                status_code=400,
            )
        async with lock:
            if sid not in sessions:
                tokenizer_factory = getattr(module, "get_tokenizers", None)
                if tokenizer_factory is None:
                    # Load HTTP dependencies only inside the launched service
                    # process.
                    # pylint: disable-next=import-outside-toplevel
                    import native_bridge

                    tokenizer_factory = native_bridge.get_tokenizers
                tokenizers = tokenizer_factory(body["model"])
                kwargs = {}
                if method == "folding":
                    # Load HTTP dependencies only inside the launched service
                    # process.
                    # pylint: disable-next=import-outside-toplevel
                    import httpx

                    async def backend(payload, session_id=sid):
                        """Call the model endpoint for this policy session."""
                        async with httpx.AsyncClient(
                            trust_env=False, timeout=21600
                        ) as client:
                            response = await client.post(
                                os.environ["SELF_CONTEXT_MODEL_URL"],
                                json=payload,
                                headers={
                                    "Authorization": (
                                        "Bearer "
                                        + os.environ.get(
                                            "MODEL_API_KEY", "EMPTY"
                                        )
                                    ),
                                    "X-Session-ID": session_id,
                                },
                            )
                            response.raise_for_status()
                            return response.json()

                    kwargs["backend"] = backend
                session = module.NativeSession(
                    sid,
                    body,
                    "qwenclaw" if benchmark == "qwenclaw" else "tb",
                    output / sid,
                    *tokenizers,
                    **kwargs,
                )
                if hasattr(session, "ctx") and hasattr(session.ctx, "http"):
                    session.ctx.http.headers["Authorization"] = (
                        "Bearer " + os.environ.get("MODEL_API_KEY", "EMPTY")
                    )
                sessions[sid] = session
        reply = await sessions[sid].handle(body)
        if body.get("stream"):
            return StreamingResponse(
                completion_events(reply), media_type="text/event-stream"
            )
        return reply

    uvicorn.run(app, host=host, port=port, **listeners.uvicorn_socket())


async def completion_events(payload: dict) -> AsyncIterator[str]:
    """Frame an existing completion as SSE with its original usage."""
    base = {key: payload[key] for key in ("id", "created", "model")}
    base["object"] = "chat.completion.chunk"
    for choice in payload["choices"]:
        message = choice["message"]
        delta = {
            key: value for (key, value) in message.items() if value is not None
        }
        if delta.get("tool_calls"):
            delta["tool_calls"] = [
                dict(call, index=index)
                for (index, call) in enumerate(delta["tool_calls"])
            ]
        chunk = dict(
            base,
            choices=[
                {
                    "index": choice.get("index", 0),
                    "delta": delta,
                    "finish_reason": choice.get("finish_reason"),
                }
            ],
        )
        yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
    yield (
        "data: "
        + json.dumps(dict(base, choices=[], usage=payload.get("usage", {})))
        + "\n\n"
    )
    yield "data: [DONE]\n\n"


def forward_server(
    upstream: str, port: int, trace_full: Path, host: str = "127.0.0.1"
) -> None:
    """Forward bytes and authentication without generation changes."""
    # Load HTTP dependencies only inside the launched service process.
    # pylint: disable=import-outside-toplevel
    import httpx
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, Response

    from .transport_trace import WireTrace, capture_wire
    # pylint: enable=import-outside-toplevel

    globals()["Request"] = Request
    app = FastAPI()
    listener = Listener(port, host)
    trace = WireTrace(
        trace_full,
        journal=True,
        initialize=os.environ.get("SELF_CONTEXT_TRANSPORT_ROLE") == "judge",
    )

    @app.get("/health")
    async def health():
        """Report that the run-owned transport listener is ready."""
        return {"status": "ok", "role": "byte-preserving-model-transport"}

    @app.api_route("/v1/{endpoint:path}", methods=["POST", "GET"])
    async def forward(endpoint: str, request: Request):
        """Forward request bytes and journal actual response or cancellation."""
        if not security.authorized(request.headers, listener):
            return JSONResponse(
                {"error": "Invalid gateway credentials"}, status_code=401
            )
        raw = await request.body()
        row = (
            await trace.begin(raw, endpoint)
            if request.method == "POST"
            else None
        )
        partial = bytearray()
        wire = bytearray()
        wire_captured = False
        status = None
        response_headers = {}
        headers = {
            **{
                key: value
                for key, value in request.headers.items()
                if key.lower()
                not in {
                    "host",
                    "content-length",
                    "authorization",
                    "x-api-key",
                    "connection",
                }
            },
            "Content-Type": "application/json",
            "Authorization": (
                "Bearer " + os.environ.get("MODEL_API_KEY", "EMPTY")
            ),
        }
        try:
            async with httpx.AsyncClient(
                trust_env=False, timeout=21600
            ) as client:
                if trace.journal:
                    # HTTP buffering only: the caller's JSON stream flag is
                    # untouched.
                    async with client.stream(
                        request.method,
                        upstream.rstrip("/") + "/" + endpoint,
                        content=raw,
                        headers=headers,
                    ) as response:
                        status, response_headers = (
                            response.status_code,
                            response.headers,
                        )
                        wire_captured = capture_wire(response, wire)
                        async for chunk in response.aiter_bytes():
                            partial.extend(chunk)
                    content = bytes(partial)
                else:
                    response = await client.request(
                        request.method,
                        upstream.rstrip("/") + "/" + endpoint,
                        content=raw,
                        headers=headers,
                    )
                    status = response.status_code
                    response_headers = getattr(response, "headers", {})
                    content = response.content
        # Close the response owner even if setup is cancelled.
        # pylint: disable-next=broad-exception-caught
        except BaseException as error:
            if row is not None:
                await trace.failure(
                    row,
                    error,
                    bytes(partial),
                    status,
                    wire=bytes(wire) if wire_captured else None,
                )
            if not isinstance(error, Exception):
                raise
            return JSONResponse(
                {"error": "Upstream transport failed"}, status_code=502
            )
        if row is not None:
            await trace.finish(
                row,
                content,
                status,
                wire=bytes(wire) if wire_captured else None,
            )
        return Response(
            content=content,
            status_code=status,
            media_type=response_headers.get("content-type", "application/json"),
        )

    uvicorn.run(app, host=host, port=port, **listeners.uvicorn_socket())
