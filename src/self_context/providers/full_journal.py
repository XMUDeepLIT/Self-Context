"""Fail-closed, full-body archives for individual HTTP clients and ASGI apps."""

import base64
import contextvars
import gzip
import hashlib
import json
import threading
import time
import traceback
import uuid
from pathlib import Path

# The public default is {}; always copy it instead of mutating it in place.
REQUEST_CONTEXT = contextvars.ContextVar(
    "REQUEST_CONTEXT", default={}  # noqa: B039
)
_PATH_LOCKS = {}
_PATH_LOCKS_GUARD = threading.Lock()


def body_fields(body):
    """Return lossless body storage and integrity metadata."""
    result = {
        "body_bytes": len(body),
        "body_sha256": hashlib.sha256(body).hexdigest(),
    }
    try:
        result["body_utf8"] = body.decode("utf-8")
    except UnicodeDecodeError:
        result["body_base64"] = base64.b64encode(body).decode("ascii")
    return result


def exception_fields(exc):
    """Return structured type, message, repr, and full traceback metadata."""
    return {
        "exception_type": (f"{type(exc).__module__}.{type(exc).__qualname__}"),
        "exception_message": str(exc),
        "exception_repr": repr(exc),
        "exception_traceback": "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        ),
    }


# Backward-compatible alias retained for internal callers and unit tests.
# pylint: disable-next=invalid-name
_exception_fields = exception_fields


class FullJournal:
    """Append JSONL records, using one independent gzip member per event.

    Every write closes its file before returning. I/O and serialization errors
    propagate to the caller. No bodies or exception strings are shortened.
    """

    def __init__(self, path, *, auto_ts=True):
        """Create an archive handle without opening a persistent file."""
        self.path = Path(path)
        self.auto_ts = auto_ts
        key = str(self.path.resolve())
        with _PATH_LOCKS_GUARD:
            self._lock = _PATH_LOCKS.setdefault(key, threading.Lock())

    def write(self, eventdict):
        """Append one full event and the current request context."""
        event = dict(eventdict)
        if self.auto_ts:
            event.setdefault("ts", time.time())
        event.setdefault("context", dict(REQUEST_CONTEXT.get()))
        payload = (
            json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode("utf-8")
        with self._lock, self.path.open("ab") as raw:
            if self.path.suffix == ".gz":
                with gzip.GzipFile(
                    filename="",
                    mode="wb",
                    fileobj=raw,
                    compresslevel=1,
                    mtime=0,
                ) as member:
                    member.write(payload)
                    member.flush()
            else:
                raw.write(payload)
            raw.flush()


class ASGIArchive:
    """Transparently tee HTTP ASGI messages and archive complete raw bodies.

    Unconsumed requests, disconnects, failed sends, and interrupted responses
    are explicitly incomplete. Non-HTTP scopes pass through unchanged.
    """

    def __init__(self, app, journal):
        """Wrap an ASGI app with a full-body archive."""
        self.app = app
        self.journal = journal

    async def __call__(self, scope, receive, send):
        """Run an ASGI request with isolated context and lossless capture."""
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request_id = str(uuid.uuid4())
        headers = scope.get("headers", [])
        episode = next(
            (
                value.decode("latin-1")
                for key, value in headers
                if key.lower() == b"x-self-context-episode"
            ),
            None,
        )
        context = dict(REQUEST_CONTEXT.get())
        context.update(request_id=request_id, episode=episode)
        token = REQUEST_CONTEXT.set(context)
        request_body = bytearray()
        response_body = bytearray()
        request_complete = False
        response_complete = False
        response_status = None
        error = {}

        async def tee_receive():
            nonlocal request_complete
            message = await receive()
            if message["type"] == "http.request":
                request_body.extend(message.get("body", b""))
                if not message.get("more_body", False):
                    request_complete = True
            return message

        async def tee_send(message):
            nonlocal response_status, response_complete
            if message["type"] == "http.response.start":
                response_status = message["status"]
            elif message["type"] == "http.response.body":
                response_body.extend(message.get("body", b""))
            await send(message)
            if message["type"] == "http.response.body" and not message.get(
                "more_body", False
            ):
                response_complete = True

        try:
            return await self.app(scope, tee_receive, tee_send)
        except BaseException as exc:
            error = exception_fields(exc)
            raise
        finally:
            try:
                self.journal.write(
                    {
                        "event": "asgi_request",
                        "channel": "harness",
                        "exchange_id": request_id,
                        "method": scope.get("method"),
                        "path": scope.get("path"),
                        "raw_path": body_fields(scope.get("raw_path", b"")),
                        "query_recorded": False,
                        "headers_recorded": False,
                        "complete": request_complete,
                        **body_fields(bytes(request_body)),
                        **error,
                    }
                )
                self.journal.write(
                    {
                        "event": "asgi_response",
                        "channel": "harness",
                        "exchange_id": request_id,
                        "status": response_status,
                        "headers_recorded": False,
                        "complete": response_complete and not error,
                        **body_fields(bytes(response_body)),
                        **error,
                    }
                )
            finally:
                REQUEST_CONTEXT.reset(token)
