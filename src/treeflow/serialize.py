"""Serialize context graphs, histories, and operation errors as XML."""

from __future__ import annotations

from .graph import Graph


def _esc(value: str) -> str:
    """Only what would break the attribute itself."""
    return str(value).replace('"', "'").replace("\n", " ")


def _attrs(node) -> str:
    parts = [f'id="{node.id}"', f'type="{_esc(node.type)}"']
    if node.parents:
        parts.append(f'parents="{",".join(node.parents)}"')
    if node.action:
        parts.append(f'action="{_esc(node.action)}"')
    if node.status:
        parts.append(f'status="{_esc(node.status)}"')
    # Attributes the model invented, rendered back exactly as it wrote them.
    for key, value in getattr(node, "attrs", {}).items():
        parts.append(f'{key}="{_esc(value)}"')
    if node.v > 1:
        parts.append(f'v="{node.v}"')
    return " ".join(parts)


def serialize_graph2(graph: Graph, indent: str = "  ") -> str:
    """treeflow2's working graph: same tag the model writes, minus the `op`."""
    lines = ["<graph>"]
    for node_id in graph.order:
        node = graph.nodes[node_id]
        if node.removed or node.type == "observation":
            continue
        lines.append(f"{indent}<node {_attrs(node)}>{node.content}</node>")
    lines.append("</graph>")
    return "\n".join(lines)


def serialize_graph(graph: Graph, indent: str = "  ") -> str:
    """Flat node list in creation order."""
    lines = ["<context>"]
    for node_id in graph.order:
        node = graph.nodes[node_id]
        if node.removed:  # retracted: out of the context, still in the history
            continue
        content = node.content
        if "\n" in content:
            body = (
                "\n"
                + "\n".join(indent * 2 + ln for ln in content.split("\n"))
                + "\n"
                + indent
            )
        else:
            body = content
        lines.append(f"{indent}<node {_attrs(node)}>{body}</node>")
    lines.append("</context>")
    return "\n".join(lines)


def serialize_flat_history(
    steps: list[tuple[str, str]], indent: str = "  ", start: int = 1
) -> str:
    """Serialize baseline action and observation history in XML."""
    lines = ["<history>"]
    for i, (action, observation) in enumerate(steps, start=start):
        lines.append(f'{indent}<step n="{i}">')
        lines.append(f"{indent * 2}<action>{action}</action>")
        lines.append(f"{indent * 2}<observation>{observation}</observation>")
        lines.append(f"{indent}</step>")
    lines.append("</history>")
    return "\n".join(lines)


def serialize_errors(errors: list, indent: str = "  ") -> str:
    """Render operation errors for the actor to repair on the next turn."""
    if not errors:
        return ""
    lines = ["<protocol_errors>"]
    for e in errors:
        lines.append(
            f'{indent}<error op="{e.op}" target="{e.target}">{e.reason}</error>'
        )
    lines.append("</protocol_errors>")
    return "\n".join(lines)
