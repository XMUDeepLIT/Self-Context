"""Self-Context: inference-time working graph and reversible history gateway.

Self-Context sits transparently between an existing agent harness (OpenAI Chat
Completions or Anthropic Messages) and any upstream LLM provider:

    Agent Harness  <-->  Self-Context Gateway  <-->  Upstream LLM Provider
      (tools, env)          c_t = F_t (+) G_t          (OpenAI / Anthropic)

At each turn t, the model emits optional XML context operations alongside its
native tool calls or final answer:
  - Working graph G_t (`add`, `edit`, `link`, `remove`): editable directed
    working graph of `goal`, `subgoal`, `finding`, `hypothesis`, `plan`, and
    `answer` nodes managed by G.
  - Critical history F_t (`fold`, `unfold`): whole-turn compression of
    (h_i, a_i, o_i) into a concise summary note managed by T, with lossless
    restoration from the native history H_t on demand.

Package layout
--------------
- `self_context.gateway`    ASGI gateway (`GatewayConfig`, `create_app`)
- `self_context.protocols`  Wire codecs (OpenAI <-> Portable <-> Anthropic)
- `self_context.providers`  Upstream transports, SSE relays, and full journals
- `self_context.engine`     Core `Graph`/`Node`/`Version`, XML parser &
                            serializer, and the `proxy` turn-execution pipeline
- `self_context.execution`  Reproducible benchmark planners, sandboxes, and
                            owned service lifecycles (BCP, TB 2.1, QwenClaw)
- `self_context.demo`       Offline scripted quick-start walkthrough
- `self_context.doctor`     Read-only environment & dependency readiness check
"""

from __future__ import annotations

from typing import TYPE_CHECKING

__version__ = "0.1.0"

__all__ = [
    "ContextProfile",
    "ContextSettings",
    "GatewayConfig",
    "Graph",
    "Node",
    "Version",
    "__version__",
    "create_app",
    "serialize_graph",
]

if TYPE_CHECKING:
    from .engine.graph import Graph, Node, Version
    from .engine.proxy.settings import ContextProfile, ContextSettings
    from .engine.serialize import serialize_graph
    from .gateway import GatewayConfig, create_app


def __getattr__(name: str):  # pylint: disable=invalid-name
    """Lazily expose primary gateway and engine entrypoints.

    Deferring FastAPI and HTTPX imports keeps lightweight CLI commands
    (`self-context matrix`, `Graph()` unit tests) fast and dependency-minimal.
    """
    if name in {"GatewayConfig", "create_app"}:
        # pylint: disable-next=import-outside-toplevel
        from . import gateway

        return getattr(gateway, name)
    if name in {"Graph", "Node", "Version"}:
        # pylint: disable-next=import-outside-toplevel
        from .engine import graph

        return getattr(graph, name)
    if name == "serialize_graph":
        # pylint: disable-next=import-outside-toplevel
        from .engine import serialize

        return serialize.serialize_graph
    if name in {"ContextProfile", "ContextSettings"}:
        # pylint: disable-next=import-outside-toplevel
        from .engine.proxy import settings

        return getattr(settings, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
