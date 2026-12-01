"""Self-Context: graph-based context self-management gateway and engine."""

from __future__ import annotations

from typing import TYPE_CHECKING

__version__ = "0.1.0"

__all__ = [
    "ContextProfile",
    "ContextSettings",
    "GatewayConfig",
    "Graph",
    "Node",
    "__version__",
    "create_app",
]

if TYPE_CHECKING:
    from .engine.graph import Graph, Node
    from .engine.proxy.settings import ContextProfile, ContextSettings
    from .gateway import GatewayConfig, create_app


def __getattr__(name: str):  # pylint: disable=invalid-name
    """Lazily expose primary gateway and engine entrypoints."""
    if name in {"GatewayConfig", "create_app"}:
        # Defer FastAPI/HTTPX imports until gateway objects are requested.
        # pylint: disable-next=import-outside-toplevel
        from . import gateway

        return getattr(gateway, name)
    if name in {"Graph", "Node"}:
        # pylint: disable-next=import-outside-toplevel
        from .engine import graph

        return getattr(graph, name)
    if name in {"ContextProfile", "ContextSettings"}:
        # pylint: disable-next=import-outside-toplevel
        from .engine.proxy import settings

        return getattr(settings, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
