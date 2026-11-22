"""Byte-exact HTTP evidence; no headers or exception messages are recorded."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import uuid
from pathlib import Path


def decoded(raw: bytes):
    """Decode recorded request or response bytes for readable trace records."""
    try:
        return json.loads(raw)
    except (ValueError, UnicodeError):
        return None


def encoded(raw: bytes) -> str:
    """Encode raw captured bytes without changing their contents."""
    return base64.b64encode(raw).decode("ascii")


class WireTrace:
    """Journal request dispatch and actual transport completion separately."""

    def __init__(
        self, path: Path, journal: bool = False, initialize: bool | None = None
    ):
        """Bind the run-owned trace path and request-journal policy."""
        self.path, self.journal = path, journal
        self.lock = asyncio.Lock()
        # Judge archives distinguish not-called from missing. Actor services
        # retain lazy file creation, but every submitted request is journaled.
        if initialize is None:
            initialize = journal
        if initialize:
            with open(
                self.path,
                "a",
                opener=lambda name, flags: os.open(name, flags, 0o600),
                encoding="utf-8",
            ):
                pass

    async def append(self, row: dict) -> None:
        """Append one transport event to the run-owned JSONL trace."""
        async with self.lock:
            # Persist the request journal before dispatching a model call.
            with open(  # noqa: ASYNC230
                self.path,
                "a",
                opener=lambda name, flags: os.open(name, flags, 0o600),
                encoding="utf-8",
            ) as handle:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    async def begin(self, raw: bytes, endpoint: str) -> dict:
        """Journal dispatch and return its correlation record."""
        row = {
            "call_id": uuid.uuid4().hex,
            "endpoint": endpoint,
            "request": decoded(raw),
            "request_bytes_b64": encoded(raw),
        }
        if self.journal:
            await self.append(dict(row, phase="request"))
        return row

    async def finish(
        self, row: dict, raw: bytes, status: int, *, wire: bytes | None = None
    ) -> None:
        """Record the actual completed response and provider usage."""
        await self.append(
            dict(
                row,
                phase="response",
                response=decoded(raw),
                response_bytes_b64=encoded(raw),
                status=status,
                **(
                    {"response_wire_bytes_b64": encoded(wire)}
                    if wire is not None
                    else {}
                ),
            )
        )

    async def failure(
        self,
        row: dict,
        error: BaseException,
        partial: bytes = b"",
        status: int | None = None,
        *,
        wire: bytes | None = None,
    ) -> None:
        """Record transport failure or cancellation without inventing usage."""
        await self.append(
            dict(
                row,
                phase="error",
                response=decoded(partial),
                status=status,
                response_bytes_b64=encoded(partial),
                error={
                    "type": type(error).__name__,
                    "complete_response_received": False,
                },
                **(
                    {"response_wire_bytes_b64": encoded(wire)}
                    if wire is not None
                    else {}
                ),
            )
        )


def capture_wire(response, sink: bytearray) -> bool:
    """Capture the original HTTP stream before decoding.

    response_bytes_b64 retains HTTPX's decoded-body semantics for existing
    readers;
    response_wire_bytes_b64 additionally retains compressed/partial provider
    bytes.
    """
    # Load HTTPX only when starting the recording transport.
    # pylint: disable-next=import-outside-toplevel
    import httpx

    stream = getattr(response, "stream", None)
    if not isinstance(stream, httpx.AsyncByteStream) or getattr(
        response, "is_stream_consumed", False
    ):
        return False

    class Capture(httpx.AsyncByteStream):
        """Forward an HTTP stream while collecting its original wire bytes."""

        async def __aiter__(self):
            """Yield original chunks and retain their wire bytes."""
            async for chunk in stream:
                sink.extend(chunk)
                yield chunk

        async def aclose(self):
            """Close the wrapped response stream."""
            await stream.aclose()

    response.stream = Capture()
    return True
