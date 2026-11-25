"""Native OpenAI byte relay with cancellation cleanup and local recording."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

import httpx
from fastapi.responses import JSONResponse, StreamingResponse

from .stream_record import StreamEvidence, b64


class ClosingStreamResponse(StreamingResponse):
    """Close provider responses even before their first iteration."""

    def __init__(self, *args, close: Callable[[], Awaitable[None]], **kwargs):
        """Bind the response body and its cancellation-safe close callback."""
        super().__init__(*args, **kwargs)
        self.close = close

    async def __call__(self, scope, receive, send):
        """Forward ASGI events and retain disconnect-aware stream cleanup."""
        try:
            await super().__call__(scope, receive, send)
        finally:
            await asyncio.shield(self.close())


async def relay_openai(req, body, backend, store, recorder, audit):
    """Relay native OpenAI SSE while recording actual request and usage."""
    send = dict(body)
    if backend.model:
        send["model"] = backend.model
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
    context = backend.stream_raw(send)

    def actual_request(response_or_error):
        """Read the bytes actually dispatched on the native provider request."""
        try:
            return bytes(response_or_error.request.content)
        except (AttributeError, RuntimeError, httpx.RequestNotRead):
            return None

    def row():
        """Build a trace row using the captured provider result."""
        return {
            "ts": time.time(),
            "wire": "openai",
            "mode": "passthrough",
            "model": req.model,
            "session_id": session.session_id,
            "session_match": match,
            "turn": session.n_turns,
            "streamed": True,
        }

    try:
        # Response ownership transfers to the returned streaming body.
        # pylint: disable-next=unnecessary-dunder-call
        response = await context.__aenter__()
    except BaseException as exc:
        evidence = StreamEvidence(
            body, actual_request(exc), error=type(exc).__name__
        )
        evidence.harness_observed = False
        evidence.record_full(req, session, match, row())
        raise
    evidence = StreamEvidence(
        body, actual_request(response), status=response.status_code
    )
    closing: asyncio.Task | None = None
    recorded, iterator_started = False, False

    async def close():
        """Close the active provider response without resending its request."""
        nonlocal closing
        if closing is None:
            closing = asyncio.create_task(context.__aexit__(None, None, None))
        await asyncio.shield(closing)

    def finalize(*, legacy_summary: bool):
        """Record the final stream and delivered conversation."""
        nonlocal recorded
        if recorded:
            return
        recorded = True
        evidence.wire_capture = response.extensions.get(
            "self_context_wire_capture"
        )
        # Capture bytes, including partial or malformed deltas, before summary
        # parsing.
        evidence.record_full(req, session, match, row())
        audit.write(
            "audit.jsonl",
            wire="openai",
            harness_request=body,
            harness_response_sse=b"".join(evidence.harness_chunks).decode(
                "utf-8", "replace"
            ),
            harness_response_sse_bytes_base64=b64(
                b"".join(evidence.harness_chunks)
            ),
            provider_sse_decoded_bytes_base64=b64(
                b"".join(evidence.provider_chunks)
            ),
            session_id=session.session_id,
            turn=session.n_turns,
            stream_completed=evidence.provider_eof,
            error=evidence.error,
        )
        current = row()
        if legacy_summary:
            # Summary counters default to zero; full records track unknown usage
            # separately.
            parsed = evidence.assembled()
            message, usage = parsed["message"], parsed["usage"] or {}
            if evidence.provider_eof:
                store.register(session, req.messages, message)
            recorder.turn(
                dict(
                    current,
                    stream_completed=evidence.provider_eof,
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                )
            )

    if response.status_code >= 400:
        outgoing = JSONResponse(
            {
                "error": {
                    "type": "api_error",
                    "message": "Model provider request failed",
                }
            },
            status_code=response.status_code,
        )
        evidence.provider_body_format, evidence.harness_body_format = (
            "http-error-body",
            "json-error-body",
        )
        evidence.error = "Model provider request failed"
        evidence.harness_chunks.append(outgoing.body)
        try:
            evidence.provider_chunks.append(await response.aread())
            evidence.provider_eof = True
        finally:
            await close()
            finalize(legacy_summary=False)
        return outgoing

    async def relay():
        """Yield the provider's original SSE bytes to the harness."""
        nonlocal iterator_started
        iterator_started = True
        try:
            async for chunk in response.aiter_bytes():
                evidence.provider_chunks.append(chunk)
                evidence.harness_chunks.append(chunk)
                yield chunk
            evidence.provider_eof = True
        except httpx.HTTPError:
            evidence.error = "Model provider stream interrupted"
            chunk = (
                b'data: {"error":{"type":"api_error","message":"Model '
                b'provider stream interrupted"}}\n\n'
            )
            evidence.harness_chunks.append(chunk)
            yield chunk
        except BaseException as exc:
            evidence.error = type(exc).__name__
            raise
        finally:
            await close()
            finalize(legacy_summary=True)

    async def finish_close():
        """Finish owned stream cleanup after downstream cancellation."""
        await close()
        # Cancellation can happen after headers but before generator startup.
        if not recorded:
            evidence.error = evidence.error or "Stream closed before iteration"
            finalize(legacy_summary=iterator_started)

    return ClosingStreamResponse(
        relay(),
        close=finish_close,
        media_type="text/event-stream",
        headers={
            "X-Self-Context-Mode": "passthrough",
            "X-Self-Context-Session": session.session_id,
            "X-Self-Context-Match": match,
        },
    )
