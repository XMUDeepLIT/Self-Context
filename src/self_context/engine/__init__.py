"""Core working-graph data structures, XML parser/serializer, and turn proxy.

Submodules
----------
- `graph`      Versioned working graph (`Graph`, `Node`, `Version`, `OpError`)
- `parse`      Tolerant XML extraction for `<graph>`, `<operations>`, `<commit>`
- `serialize`  Deterministic XML rendering for graphs, histories, and errors
- `proxy`      Session prefix matching, `c_t = F_t (+) G_t` assembly, and turn
               execution across `self_context`, `passthrough`, `sla`, `flat_xml`
- `env_bcp`    BrowseComp-Plus BM25/dense corpus search & document reader
- `judge_bcp`  BrowseComp-Plus LLM-as-a-Judge grading client
"""

from .graph import Graph, Node, Version
from .serialize import (
    serialize_errors,
    serialize_flat_history,
    serialize_graph,
    serialize_graph2,
)

__all__ = [
    "Graph",
    "Node",
    "Version",
    "serialize_errors",
    "serialize_flat_history",
    "serialize_graph",
    "serialize_graph2",
]
