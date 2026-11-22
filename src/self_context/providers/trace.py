"""Local HTTP body recording with authentication headers excluded."""

from __future__ import annotations

import base64
import json
import tempfile
import time
from pathlib import Path
from threading import Lock
from typing import Any

import httpx


class WireTrace:
    """Append request and response records without authentication headers."""

    def __init__(self, directory: str | Path | None = None):
        """Configure the trace directory and check its local writability."""
        self.directory = Path(directory) if directory else None
        self._lock = Lock()
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            # Check directory writability during configuration.
            with tempfile.TemporaryFile(dir=self.directory):
                pass

    def write(self, filename: str, **fields: Any) -> None:
        """Append one JSON wire record when tracing is enabled."""
        if self.directory is None:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        with (
            self._lock,
            (self.directory / filename).open("a", encoding="utf-8") as fh,
        ):
            fh.write(
                json.dumps(
                    {"ts": time.time(), **fields},
                    ensure_ascii=False,
                    default=str,
                )
                + "\n"
            )


class _CaptureStream(httpx.AsyncByteStream):
    """Forward response bytes while collecting the exact received payload."""

    def __init__(self, stream: httpx.AsyncByteStream, finish):
        """Bind the upstream byte stream and its final-capture callback."""
        self.stream, self.finish, self.chunks = stream, finish, []
        self.done = False

    async def __aiter__(self):
        """Yield original response bytes while retaining a trace copy."""
        try:
            async for chunk in self.stream:
                self.chunks.append(chunk)
                yield chunk
        except BaseException:
            self._finish("Response stream interrupted")
            raise
        else:
            self._finish(None)

    def _finish(self, error):
        """Publish the captured response after reading or closing its stream."""
        if not self.done:
            self.done = True
            self.finish(b"".join(self.chunks), error)

    async def aclose(self):
        """Close the wrapped transport or response stream."""
        self._finish("Response stream closed before completion")
        await self.stream.aclose()


class RecordingTransport(httpx.AsyncBaseTransport):
    """Capture HTTPX request and response bodies for each attempt."""

    def __init__(
        self, inner: httpx.AsyncBaseTransport, trace: WireTrace, protocol: str
    ):
        """Wrap the provider transport with protocol-specific wire recording."""
        self.inner, self.trace, self.protocol = inner, trace, protocol

    async def handle_async_request(
        self, request: httpx.Request
    ) -> httpx.Response:
        """Send the actual request and wrap its response for wire capture."""
        raw_request = await request.aread()
        body = raw_request.decode("utf-8", "replace")
        # Do not include URL userinfo/query or headers (API keys can live in
        # either).
        row = {
            "provider": self.protocol,
            "method": request.method,
            "path": request.url.path,
            "request": body,
            "request_bytes_base64": (
                base64.b64encode(raw_request).decode("ascii")
            ),
        }
        try:
            response = await self.inner.handle_async_request(request)
        except BaseException as exc:
            self.trace.write(
                "provider-wire.jsonl", **row, error=type(exc).__name__
            )
            raise

        capture = dict(
            row,
            status=response.status_code,
            response_content_encoding=response.headers.get("content-encoding"),
            response_capture_point=(
                "transport-http-entity-" "before-content-decoding"
            ),
        )
        response.extensions["self_context_wire_capture"] = capture

        def finish(data, error):
            """Save the final response capture for this request."""
            capture.update(
                response=data.decode("utf-8", "replace"),
                response_bytes_base64=base64.b64encode(data).decode("ascii"),
                error=error,
            )
            self.trace.write(
                "provider-wire.jsonl",
                **row,
                status=response.status_code,
                response=data.decode("utf-8", "replace"),
                response_bytes_base64=base64.b64encode(data).decode("ascii"),
                response_content_encoding=capture["response_content_encoding"],
                response_capture_point=capture["response_capture_point"],
                error=error,
            )

        if response.is_stream_consumed:
            finish(response.content, None)
        else:
            response.stream = _CaptureStream(response.stream, finish)
        return response

    async def aclose(self):
        """Close the wrapped transport or response stream."""
        await self.inner.aclose()
