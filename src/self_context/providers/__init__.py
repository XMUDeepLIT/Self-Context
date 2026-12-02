"""Async upstream model backends and credential-safe HTTP wire tracing.

Exposes ``OpenAIBackend`` and ``AnthropicBackend`` behind the uniform
``ModelBackend`` interface, paired with ``WireTrace`` for opt-in request and
response body archival that strips authentication headers and URL query keys.
"""

from .anthropic import AnthropicBackend
from .base import ModelBackend, ModelTransport, ProviderError
from .openai import OpenAIBackend
from .trace import WireTrace

__all__ = [
    "AnthropicBackend",
    "ModelBackend",
    "ModelTransport",
    "OpenAIBackend",
    "ProviderError",
    "WireTrace",
]
