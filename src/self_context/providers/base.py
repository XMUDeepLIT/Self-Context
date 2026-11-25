"""Model transport and backend interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from self_context.engine.proxy.ptypes import UpstreamReply
from self_context.engine.proxy.upstream import UpstreamError


class ProviderError(UpstreamError):
    """Payload-free error with the provider's HTTP status."""

    def __init__(
        self, status: int, message: str = "Model provider request failed"
    ):
        """Store a provider status and payload-free error message."""
        super().__init__(message)
        self.status = status


class ModelTransport(ABC):
    """Async HTTP contract used by provider backends."""

    @abstractmethod
    async def post(self, path: str, body: dict[str, Any]) -> tuple[int, Any]:
        """Send a provider request and return its status and decoded JSON."""

    @abstractmethod
    async def aclose(self) -> None:
        """Release resources owned by this transport or backend."""


class ModelBackend(ABC):
    """Provider interface consumed by the context-management engine."""

    protocol: str
    model: str

    @abstractmethod
    async def raw(self, body: dict[str, Any]) -> tuple[int, Any]:
        """Send a complete wire request without changing generation settings."""

    @abstractmethod
    async def chat(self, messages: list[dict], **kwargs: Any) -> UpstreamReply:
        """Generate one reply from the engine's conversation representation."""

    @abstractmethod
    async def aclose(self) -> None:
        """Release resources owned by this transport or backend."""
