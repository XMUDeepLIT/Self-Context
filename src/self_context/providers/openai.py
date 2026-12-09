"""OpenAI model backend."""

from __future__ import annotations

import re

import httpx

from self_context.engine.proxy.settings import RuntimeSettings
from self_context.engine.proxy.turn_helpers import ctx_room
from self_context.engine.proxy.upstream import Upstream, UpstreamError

from .base import ModelBackend
from .trace import RecordingTransport, WireTrace


class OpenAIBackend(ModelBackend):
    """OpenAI transport with wire recording and native usage accounting."""

    protocol = "openai"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        runtime: RuntimeSettings | None = None,
        stream_upstream: bool | None = None,
        extra: dict | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        trace: WireTrace | None = None,
    ):
        """Configure the model transport and attach optional wire recording."""
        if max_tokens is not None and (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 1
        ):
            raise ValueError(
                "OpenAI max_tokens configuration must be a positive integer"
            )
        self.max_tokens = max_tokens
        self.upstream = Upstream(
            base_url,
            api_key,
            model,
            timeout,
            runtime,
            stream=stream_upstream,
        )
        if extra is not None:
            self.upstream.extra = dict(extra)
        self.model = self.upstream.model
        # Install wire recording before the client sends requests.
        if transport is not None:
            self.upstream._client._transport = RecordingTransport(
                transport, trace or WireTrace(), self.protocol
            )
        elif trace and trace.directory:
            self.upstream._client._transport = RecordingTransport(
                self.upstream._client._transport, trace, self.protocol
            )

    async def raw(self, body):
        """Send an OpenAI wire request through the configured upstream."""
        defaulted = (
            self.max_tokens is not None
            and body.get("max_tokens") is None
            and body.get("max_completion_tokens") is None
        )
        send = dict(body, max_tokens=self.max_tokens) if defaulted else body
        status, data = await self.upstream.raw(send)
        if defaulted and status == 400:
            room = ctx_room(str(data))
            if room is not None and 0 < room < (self.max_tokens or 0):
                status, data = await self.upstream.raw(
                    dict(body, max_tokens=room)
                )
        return status, data

    async def chat(self, messages, **kwargs):
        """Generate a reply and retain the upstream HTTP status on errors."""
        defaulted = self.max_tokens is not None and not kwargs.get("max_tokens")
        call_kwargs = (
            dict(kwargs, max_tokens=self.max_tokens) if defaulted else kwargs
        )
        try:
            return await self.upstream.chat(messages, **call_kwargs)
        except UpstreamError as exc:
            if defaulted:
                room = ctx_room(str(exc))
                if room is not None and 0 < room < (self.max_tokens or 0):
                    try:
                        return await self.upstream.chat(
                            messages, **dict(kwargs, max_tokens=room)
                        )
                    except UpstreamError as retry_exc:
                        exc = retry_exc
            # Extract HTTP status for the gateway's payload-free public error.
            # The core uses the internal exception text for context-room
            # handling.
            match = re.match(r"upstream (\d{3}):", str(exc))
            if match:
                exc.status = int(match.group(1))
            raise

    def stream_raw(self, body):
        """Return the provider's original streaming response iterator."""
        if (
            self.max_tokens is not None
            and body.get("max_tokens") is None
            and body.get("max_completion_tokens") is None
        ):
            body = dict(body, max_tokens=self.max_tokens)
        return self.upstream.stream_raw(body)

    async def aclose(self):
        """Close the backend's owned HTTP client."""
        await self.upstream.aclose()
