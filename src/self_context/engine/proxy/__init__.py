"""Turn-execution proxy assembling active context `c_t = F_t (+) G_t`.

Each incoming harness request passes through four stages:
1. **Wire normalization (`adapters`, `session`)**: Convert OpenAI or Anthropic
   messages into a `ProxyRequest` and resolve the episode `Session` via rolling
   message-prefix hashes (with a weak-key fallback if history is rewritten).
2. **Context assembly (`native_context`, `native_history`, `native_protocol`)**:
   Restore stripped `<graph>` blocks on unfolded turns, replace folded turns
   `(h_i, a_i, o_i)` with one-line summary notes (`F_t`), and inject the active
   working graph (`G_t`) plus context-budget telemetry.
3. **Guarded generation (`pipeline`, `native_turn`, `delivery`, `upstream`)**:
   Call the upstream model, repair empty/malformed/truncated outputs within the
   configured retry budget, and enforce harness-visible `max_tokens` caps.
4. **Operation commit & trace (`native_parser`, `native_ops`, `turn_record`)**:
   Apply `<graph>` and `fold`/`unfold` updates to the `Session`, strip protocol
   markup from the assistant reply handed back to the harness, and record JSONL
   turn diagnostics.
"""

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
