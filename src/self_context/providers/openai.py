"""OpenAI model backend."""

from __future__ import annotations

import re

import httpx

from self_context.engine.proxy.settings import RuntimeSettings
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
        timeout: float | None = None,
        runtime: RuntimeSettings | None = None,
        extra: dict | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        trace: WireTrace | None = None,
    ):
        """Configure the model transport and attach optional wire recording."""
        self.upstream = Upstream(base_url, api_key, model, timeout, runtime)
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
        return await self.upstream.raw(body)

    async def chat(self, messages, **kwargs):
        """Generate a reply and retain the upstream HTTP status on errors."""
        try:
            return await self.upstream.chat(messages, **kwargs)
        except UpstreamError as exc:
            # Extract HTTP status for the gateway's payload-free public error.
            # The core uses the internal exception text for context-room
            # handling.
            match = re.match(r"upstream (\d{3}):", str(exc))
            if match:
                exc.status = int(match.group(1))
            raise

    def stream_raw(self, body):
        """Return the provider's original streaming response iterator."""
        return self.upstream.stream_raw(body)

    async def aclose(self):
        """Close the backend's owned HTTP client."""
        await self.upstream.aclose()
