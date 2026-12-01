"""Compatibility entrypoint for the shared native_bridge runtime."""

from baselines.context_policies.native_bridge import (
    BridgeProtocol,
    InfrastructureFailure,
    MethodBudget,
    NativeSession,
    ProtocolFailure,
    get_tokenizers,
    key,
    log,
    payload,
    text,
)

__all__ = [
    "BridgeProtocol",
    "InfrastructureFailure",
    "MethodBudget",
    "NativeSession",
    "ProtocolFailure",
    "get_tokenizers",
    "key",
    "log",
    "payload",
    "text",
]
