"""OpenAI- and Anthropic-compatible context-management proxy."""

from .ptypes import MODES, Mode
from .settings import (
    ContextProfile,
    ContextSettings,
    DeliverySettings,
    NodeGuidance,
    ReActSettings,
    RuntimeSettings,
    current_settings,
    initialize_settings,
    use_settings,
)

__all__ = [
    "MODES",
    "ContextProfile",
    "ContextSettings",
    "DeliverySettings",
    "Mode",
    "NodeGuidance",
    "ReActSettings",
    "RuntimeSettings",
    "current_settings",
    "initialize_settings",
    "use_settings",
]

# Proxy protocol version recorded on each trace row.
PROXY_VERSION = "1.0.1"
