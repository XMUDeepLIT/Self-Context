"""Anthropic model backend with an OpenAI-shaped core interface."""

from __future__ import annotations

from typing import Any

from self_context.engine.proxy.ptypes import UpstreamReply
from self_context.protocols import ProtocolError, codec_for

from .base import ModelBackend, ModelTransport, ProviderError
from .transport import HTTPTransport


class AnthropicBackend(ModelBackend):
    """Anthropic transport with native and portable conversation paths."""

    protocol = "anthropic"

    def __init__(
        self,
        *,
        model: str,
        max_tokens: int,
        transport: ModelTransport | None = None,
        extra: dict[str, Any] | None = None,
        **http_options: Any,
    ):
        """Bind the provider transport, model, and fallback output allowance."""
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 1
        ):
            raise ValueError(
                "Anthropic max_tokens configuration must be a positive integer"
            )
        self.model, self.max_tokens = model, max_tokens
        self.extra = {} if extra is None else extra
        if not isinstance(self.extra, dict):
            # Keep ValueError for the existing schema-validation API.
            raise ValueError(  # noqa: TRY004
                "SELF_CONTEXT_UPSTREAM_EXTRA must be a JSON object"
            )
        self.extra = dict(self.extra)
        self.transport = transport or HTTPTransport(**http_options)
        self.openai, self.anthropic = (
            codec_for("openai"),
            codec_for("anthropic"),
        )

    async def native_raw(self, body: dict) -> tuple[int, Any]:
        """Send an unchanged native Anthropic request."""
        canonical = self.anthropic.decode_request(body)
        canonical.stream = False
        if self.model:
            canonical.model = self.model
        send = self.anthropic.encode_request(canonical)
        send["stream"] = False
        return await self.transport.post("messages", send)

    async def raw(self, body):
        """Translate an engine request to the Anthropic provider."""
        canonical = self.openai.decode_request(body)
        canonical.stream = False
        canonical.model = self.model or canonical.model
        if canonical.max_tokens is None:
            canonical.max_tokens = self.max_tokens
        native = self.anthropic.encode_request(canonical)
        status, data = await self.native_raw(native)
        if status >= 400:
            return status, {
                "error": {
                    "type": "upstream_error",
                    "message": "Model provider request failed",
                }
            }
        response = self.anthropic.decode_response(data)
        response.message.content_format = None
        normalized = self.openai.encode_response(response)
        message = normalized["choices"][0]["message"]
        # The core consumes assistant text as a string.
        if isinstance(message.get("content"), list):
            blocks = message["content"]
            if any(block.get("type") != "text" for block in blocks):
                raise ProtocolError(
                    "Model response content cannot be consumed by the core"
                )
            message["content"] = (
                "".join(block["text"] for block in blocks) or None
            )
        normalized.setdefault("created", 0)
        return status, normalized

    async def chat(
        self,
        messages,
        *,
        model=None,
        max_tokens=None,
        temperature=None,
        stop=None,
        extra=None,
        tools=None,
        tool_choice=None,
    ):
        """Generate a reply while retaining native stop and usage metadata."""
        body = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
        }
        for key, value in (
            ("temperature", temperature),
            ("stop", stop),
            ("tools", tools),
            ("tool_choice", tool_choice),
        ):
            if value is not None:
                body[key] = value
        body.update(self.extra)
        body.update(extra or {})
        status, data = await self.raw(body)
        if status >= 400:
            raise ProviderError(status)
        msg = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        return UpstreamReply(
            text=msg.get("content") or "",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            reasoning=msg.get("reasoning_content") or "",
            raw=data,
            tool_calls=list(msg.get("tool_calls") or []),
            request_body=body,
        )

    async def aclose(self):
        """Close the backend's owned provider transport."""
        await self.transport.aclose()
