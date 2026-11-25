"""Anthropic HTTP transport with transient-error retries."""

from __future__ import annotations

import asyncio

import httpx

from self_context.engine.proxy.settings import current_settings

from .base import ModelTransport, ProviderError
from .trace import RecordingTransport, WireTrace


class HTTPTransport(ModelTransport):
    """Authenticated Anthropic HTTP transport with request recording."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        version: str = "2023-06-01",
        timeout: float = 900,
        retries: int | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        trace: WireTrace | None = None,
    ):
        """Configure the API base, headers, timeout, and owned HTTP client."""
        self.retries = (
            current_settings().runtime.upstream_retries
            if retries is None
            else retries
        )
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            timeout=timeout,
            trust_env=False,
            headers={"x-api-key": api_key, "anthropic-version": version},
            transport=RecordingTransport(
                transport or httpx.AsyncHTTPTransport(retries=0),
                trace or WireTrace(),
                "anthropic",
            ),
            limits=httpx.Limits(
                max_connections=None, max_keepalive_connections=200
            ),
        )

    async def post(self, path, body):
        """Record and send one Anthropic API request."""
        for attempt in range(self.retries + 1):
            try:
                response = await self.client.post(path, json=body)
            except httpx.TransportError as exc:
                if attempt == self.retries:
                    raise ProviderError(
                        502, "Model provider connection failed"
                    ) from exc
            else:
                if (
                    response.status_code != 429
                    and response.status_code < 500
                    or attempt == self.retries
                ):
                    try:
                        return response.status_code, response.json()
                    except ValueError:
                        raise ProviderError(
                            502, "Model provider returned invalid JSON"
                        ) from None
            await asyncio.sleep(min(60, 2**attempt))
        raise ProviderError(502)

    async def aclose(self):
        """Close the owned HTTP client and release its connections."""
        await self.client.aclose()
