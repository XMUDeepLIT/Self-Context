"""TB FoldAgent entrypoint with strict native tool binding."""

from baselines.context_policies.folding_bridge import (
    INSTRUCTIONS,
    SESSIONS,
    TOKENIZERS,
    UPSTREAM,
    VIRTUAL_TOOLS,
    BridgeProtocol,
    Codec,
    D,
    MethodBudget,
    NativeAPI,
    NativeEnvironment,
    encode_assistant,
    get_tokenizers,
    invalid_tool_arguments,
    key,
    log,
    native_chat,
    visible,
)

__all__ = [
    "INSTRUCTIONS",
    "SESSIONS",
    "TOKENIZERS",
    "UPSTREAM",
    "VIRTUAL_TOOLS",
    "BridgeProtocol",
    "Codec",
    "D",
    "MethodBudget",
    "NativeAPI",
    "NativeEnvironment",
    "NativeSession",
    "encode_assistant",
    "get_tokenizers",
    "invalid_tool_arguments",
    "key",
    "log",
    "native_chat",
    "visible",
]

from baselines.context_policies.folding_bridge import (
    NativeSession as BaseSession,
)


class NativeSession(BaseSession):
    """Reject malformed native calls and ordinary TB replies without tools."""

    strict_tool_binding = True
