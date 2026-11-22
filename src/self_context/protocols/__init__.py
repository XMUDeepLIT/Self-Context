"""Translate OpenAI and Anthropic message protocols."""

from .anthropic import AnthropicCodec
from .base import (
    CanonicalRequest,
    CanonicalResponse,
    Content,
    Message,
    MessageCodec,
    ProtocolError,
    StreamOptions,
    Tool,
    Usage,
)
from .openai import OpenAICodec


def codec_for(protocol: str) -> MessageCodec:
    """Return an independent codec for an exact protocol name."""
    if protocol == "openai":
        return OpenAICodec()
    if protocol == "anthropic":
        return AnthropicCodec()
    raise ProtocolError("Unsupported message protocol")


__all__ = [
    "AnthropicCodec",
    "CanonicalRequest",
    "CanonicalResponse",
    "Content",
    "Message",
    "MessageCodec",
    "OpenAICodec",
    "ProtocolError",
    "StreamOptions",
    "Tool",
    "Usage",
    "codec_for",
]
