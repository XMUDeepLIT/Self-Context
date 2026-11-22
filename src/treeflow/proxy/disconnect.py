"""Cancel ASGI request processing when the client disconnects."""

from __future__ import annotations

import asyncio

from starlette.types import ASGIApp, Receive, Scope, Send


class CancelOnDisconnect:
    """ASGI middleware that cancels abandoned POST requests."""

    def __init__(self, app: ASGIApp) -> None:
        """Wrap an ASGI application without changing its protocol interface."""
        self.app = app

    async def __call__(
        self, scope: Scope, receive: Receive, send: Send
    ) -> None:
        """Run one request while watching for a client disconnect."""
        if scope["type"] != "http" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        body_read = asyncio.Event()
        later: asyncio.Queue = (
            asyncio.Queue()
        )  # messages the watcher saw, for the app

        async def app_receive():
            if body_read.is_set():
                return await later.get()
            msg = await receive()
            if msg["type"] == "http.disconnect" or not msg.get("more_body"):
                body_read.set()
            return msg

        handler = asyncio.ensure_future(self.app(scope, app_receive, send))

        async def watch():
            await body_read.wait()
            msg = await receive()  # blocks until the client goes away
            later.put_nowait(msg)
            if msg["type"] == "http.disconnect" and not handler.done():
                handler.cancel()

        watcher = asyncio.ensure_future(watch())
        try:
            await handler
        except asyncio.CancelledError:
            if not watcher.done():  # we were cancelled from outside
                raise
        finally:
            watcher.cancel()
