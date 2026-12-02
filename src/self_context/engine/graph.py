"""Versioned context graph with editable nodes and ordered serialization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

# Types, statuses and extra attributes are free-form; these defaults support
# diagnostics.
NODE_TYPES = ("goal", "subgoal", "belief", "observation", "note")
STATUSES = ("pending", "active", "done", "failed")


RESERVED_ATTRS = {
    "op",
    "id",
    "type",
    "parents",
    "status",
    "content",
    "target",
    "ref",
    "step",
    "v",
    "action",
}
MAX_ATTR_LEN = 200


@dataclass
class Version:
    """An append-only revision of a graph node."""

    v: int
    content: str
    status: str | None
    turn: int
    op: str  # "add" | "edit" | "remove" | "shed"
    removed: bool = False


@dataclass
class Node:
    """A graph node with stable identity and append-only content revisions."""

    id: str
    type: str
    parents: list[str]
    versions: list[Version]
    created_turn: int
    # The action that produced this observation.
    action: str | None = None
    # Preserve free-form node attributes during serialization.
    attrs: dict[str, str] = field(default_factory=dict)

    @property
    def content(self) -> str:
        """Return the latest revision text."""
        return self.versions[-1].content

    @property
    def status(self) -> str | None:
        """Return the latest free-form status."""
        return self.versions[-1].status

    @property
    def v(self) -> int:
        """Return the monotonically increasing revision number."""
        return self.versions[-1].v

    @property
    def removed(self) -> bool:
        """Tombstoned: hidden from the serialized context, kept in history."""
        return self.versions[-1].removed


def _clean_attr(value) -> str:
    return " ".join(str(value or "").split())[:MAX_ATTR_LEN]


def _extra_attrs(op: dict) -> dict[str, str]:
    """Whatever the model put on the node that the runtime does not own."""
    out: dict[str, str] = {}
    for key, value in op.items():
        k = str(key).strip()
        if k in RESERVED_ATTRS or not k or not k.isidentifier():
            continue
        cleaned = _clean_attr(value)
        if cleaned:
            out[k] = cleaned
    return out


@dataclass
class OpError:
    """A recoverable operation error returned to the actor."""

    op: str
    target: str
    reason: str


@dataclass
class Graph:
    """Node table + insertion order."""

    nodes: dict[str, Node] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    _auto: int = 0
    n_noop_edits: int = 0
    n_restated: int = 0

    # ---------------------------------------------------------------- mutation

    def add(
        self,
        node_id: str,
        content: str,
        turn: int,
        # Public keyword matches the persisted node record schema.
        type: str = "note",  # pylint: disable=redefined-builtin
        parents: list[str] | None = None,
        status: str | None = None,
        action: str | None = None,
        attrs: dict[str, str] | None = None,
    ) -> None:
        """Insert a new node and its initial revision in serialization order."""
        parents = parents or []
        node = Node(
            id=node_id,
            type=type,
            parents=parents,
            versions=[
                Version(
                    v=1, content=content, status=status, turn=turn, op="add"
                )
            ],
            created_turn=turn,
            action=action,
            attrs=dict(attrs or {}),
        )
        self.nodes[node_id] = node
        self.order.append(node_id)

    def edit(
        self,
        node_id: str,
        turn: int,
        content: str | None = None,
        status: str | None = None,
    ) -> None:
        """Revise a node while retaining the previous version."""
        node = self.nodes[node_id]
        prev = node.versions[-1]
        node.versions.append(
            Version(
                v=prev.v + 1,
                content=prev.content if content is None else content,
                status=prev.status if status is None else status,
                turn=turn,
                op="edit",
                removed=prev.removed,
            )
        )

    def remove(self, node_id: str, turn: int) -> None:
        """Tombstone a node while retaining its history."""
        node = self.nodes[node_id]
        prev = node.versions[-1]
        node.versions.append(
            Version(
                v=prev.v + 1,
                content=prev.content,
                status=prev.status,
                turn=turn,
                op="remove",
                removed=True,
            )
        )

    def shed(self, node_id: str, turn: int) -> None:
        """Evict a node under the shared oldest-first context budget."""
        node = self.nodes[node_id]
        prev = node.versions[-1]
        node.versions.append(
            Version(
                v=prev.v + 1,
                content=prev.content,
                status=prev.status,
                turn=turn,
                op="shed",
                removed=True,
            )
        )

    def restore(self, node_id: str, turn: int) -> None:
        """Restore a tombstoned node without discarding its history."""
        node = self.nodes[node_id]
        prev = node.versions[-1]
        node.versions.append(
            Version(
                v=prev.v + 1,
                content=prev.content,
                status=prev.status,
                turn=turn,
                op="edit",
                removed=False,
            )
        )

    # -------------------------------------------------------------- validation

    def apply(self, ops: list[dict], turn: int) -> list[OpError]:
        """Apply valid operations and report rejected ones."""
        errors: list[OpError] = []
        for op in ops:
            kind = op.get("op")
            try:
                if kind == "add":
                    errors.extend(self._apply_add(op, turn))
                elif kind == "edit":
                    errors.extend(self._apply_edit(op, turn))
                elif kind == "remove":
                    errors.extend(self._apply_remove(op, turn))
                elif kind == "link":
                    errors.extend(self._apply_link(op, turn))
                elif kind == "upsert":
                    errors.extend(self._apply_upsert(op, turn))
                else:
                    errors.append(
                        OpError(
                            kind or "?",
                            op.get("id", ""),
                            f"unknown operation '{kind}'",
                        )
                    )
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                errors.append(
                    OpError(
                        kind or "?", op.get("id", ""), f"internal error: {exc}"
                    )
                )
        return errors

    def _apply_add(self, op: dict, turn: int) -> list[OpError]:
        node_type = (op.get("type") or "note").strip() or "note"
        node_id = (op.get("id") or "").strip()
        if not node_id:
            node_id = self._fresh_id(node_type)
        elif node_id in self.nodes:
            # Treat an existing ID in an add operation as a revision, preserving
            # references.
            content = (op.get("content") or "").strip()
            status = (op.get("status") or "").strip() or None
            if status not in STATUSES:
                status = None
            if not content and status is None:
                return [
                    OpError(
                        "add",
                        node_id,
                        "id already exists and nothing to revise",
                    )
                ]
            if self.nodes[node_id].removed:
                self.restore(node_id, turn)
                self.edit(node_id, turn, content=content or None, status=status)
                return [
                    OpError(
                        "add",
                        node_id,
                        "id was retracted earlier; restored and revised",
                    )
                ]
            self.edit(node_id, turn, content=content or None, status=status)
            return [
                OpError("add", node_id, "id already exists; applied as an edit")
            ]
        raw_parents = [
            p.strip() for p in (op.get("parents") or "").split(",") if p.strip()
        ]
        parents, errors = [], []
        for p in raw_parents:
            if p in self.nodes:
                parents.append(p)
            else:
                errors.append(
                    OpError(
                        "add", node_id, f"parent '{p}' does not exist; dropped"
                    )
                )
        if node_type == "observation":
            return [
                OpError(
                    "add",
                    node_id,
                    "observation nodes are recorded by the environment; "
                    "record your own conclusion as a node of any other type",
                )
            ]
        # Accept arbitrary statuses; diagnostics count the conventional values
        # separately.
        status = _clean_attr(op.get("status")) or None
        if node_type == "subgoal" and status is None:
            status = "pending"
        self.add(
            node_id,
            op.get("content", "").strip(),
            turn,
            node_type,
            parents,
            status,
            attrs=_extra_attrs(op),
        )
        return errors

    _PREFIX: ClassVar[dict[str, str]] = {
        "subgoal": "s",
        "belief": "b",
        "observation": "o",
        "goal": "g",
        "note": "n",
    }

    def _fresh_id(self, node_type: str) -> str:
        prefix = self._PREFIX.get(node_type, "n")
        i = 1
        while f"{prefix}{i}" in self.nodes:
            i += 1
        return f"{prefix}{i}"

    def _add_from(
        self, op: dict, node_id: str, node_type: str, turn: int
    ) -> None:
        parents = [
            p.strip()
            for p in (op.get("parents") or "").split(",")
            if p.strip() in self.nodes
        ]
        status = (op.get("status") or "").strip() or None
        if status not in STATUSES:
            status = None
        if node_type == "subgoal" and status is None:
            status = "pending"
        self.add(
            node_id,
            op.get("content", "").strip(),
            turn,
            node_type,
            parents,
            status,
        )

    def _apply_edit(self, op: dict, turn: int) -> list[OpError]:
        node_id = (op.get("target") or op.get("id") or "").strip()
        if node_id not in self.nodes:
            return [OpError("edit", node_id, "no such node")]
        status = _clean_attr(op.get("status")) or None
        errors = []
        node0 = self.nodes[node_id]
        # Edits may update parents and free-form attributes without replacing
        # the node ID.
        new_parents = [
            p.strip() for p in (op.get("parents") or "").split(",") if p.strip()
        ]
        if new_parents:
            keep = [p for p in new_parents if p in self.nodes and p != node_id]
            for p in new_parents:
                if p not in self.nodes:
                    errors.append(
                        OpError(
                            "edit",
                            node_id,
                            f"parent '{p}' does not exist; dropped",
                        )
                    )
            if keep and keep != node0.parents:
                node0.parents = keep
        extra = _extra_attrs(op)
        if extra:
            node0.attrs.update(extra)
        content = op.get("content")
        content = content.strip() if content is not None else None
        if not content:
            content = None
        if content is None and status is None:
            if new_parents or extra:
                return (
                    errors  # the re-parent / attribute update is the whole edit
                )
            return errors + [
                OpError(
                    "edit",
                    node_id,
                    "edit changed nothing (no content, no status)",
                )
            ]
        node = self.nodes[node_id]
        if content is None and status is not None and status == node.status:
            # Reject no-op status edits and report them as protocol errors.
            self.n_noop_edits += 1
            return errors + [
                OpError(
                    "edit",
                    node_id,
                    f"status is already '{status}'; nothing to change",
                )
            ]
        if (
            content is not None
            and content == node.content
            and (status is None or status == node.status)
        ):
            self.n_noop_edits += 1
            return errors + [OpError("edit", node_id, "content is unchanged")]
        self.edit(node_id, turn, content=content, status=status)
        return errors

    def _apply_upsert(self, op: dict, turn: int) -> list[OpError]:
        """Add, revise, or recognize a node stated without an operation."""
        node_id = (op.get("target") or op.get("id") or "").strip()
        if not node_id:
            return self._apply_add(op, turn)
        if node_id not in self.nodes or self.nodes[node_id].removed:
            add = dict(op, op="add", id=node_id)
            add.pop("target", None)
            return self._apply_add(add, turn)
        node = self.nodes[node_id]
        content = (op.get("content") or "").strip()
        status = _clean_attr(op.get("status")) or None
        extra = _extra_attrs(op)
        changed = (
            (content and content != node.content)
            or (status and status != node.status)
            or any(node.attrs.get(k) != v for k, v in extra.items())
        )
        if not changed:
            self.n_restated += 1
            return []
        edit = dict(op, op="edit", target=node_id)
        if content == node.content:
            edit.pop("content", None)
        if status == node.status:
            edit.pop("status", None)
        return self._apply_edit(edit, turn)

    def _apply_link(self, op: dict, turn: int) -> list[OpError]:
        """Add edges to an existing node."""
        del turn  # Link changes preserve the existing node revision.
        node_id = (op.get("target") or op.get("id") or "").strip()
        if node_id not in self.nodes:
            return [OpError("link", node_id, "no such node")]
        node = self.nodes[node_id]
        errors: list[OpError] = []
        added = 0
        for p in [
            x.strip() for x in (op.get("parents") or "").split(",") if x.strip()
        ]:
            if p == node_id:
                errors.append(
                    OpError("link", node_id, "a node cannot be its own parent")
                )
            elif p not in self.nodes:
                errors.append(
                    OpError("link", node_id, f"parent '{p}' does not exist")
                )
            elif p in node.parents:
                errors.append(
                    OpError("link", node_id, f"already linked to '{p}'")
                )
            else:
                node.parents.append(p)
                added += 1
        if not added and not errors:
            errors.append(OpError("link", node_id, "link named no parents"))
        return errors

    def _apply_remove(self, op: dict, turn: int) -> list[OpError]:
        node_id = (op.get("target") or op.get("id") or "").strip()
        if node_id not in self.nodes:
            return [OpError("remove", node_id, "no such node")]
        node = self.nodes[node_id]
        if node.removed:
            return [OpError("remove", node_id, "already removed")]
        if node.type == "goal":
            return [OpError("remove", node_id, "the goal cannot be removed")]
        self.remove(node_id, turn)
        return []

    # ------------------------------------------------------------------ stats

    def stats(self) -> dict:
        """Summarize live nodes, statuses, and operation history."""
        live = [n for n in self.nodes.values() if not n.removed]
        n_edits = sum(
            sum(1 for v in n.versions[1:] if v.op == "edit")
            for n in self.nodes.values()
        )
        n_removed = sum(
            1
            for n in self.nodes.values()
            if n.removed and n.versions[-1].op == "remove"
        )
        n_shed = sum(
            1
            for n in self.nodes.values()
            if n.removed and n.versions[-1].op == "shed"
        )
        by_type: dict[str, int] = {}
        for n in live:
            by_type[n.type] = by_type.get(n.type, 0) + 1
        multi_parent = sum(1 for n in live if len(n.parents) > 1)
        return {
            "n_nodes": len(live),
            "n_removed": n_removed,
            "n_shed": n_shed,
            "n_edits": n_edits,
            "n_multi_parent": multi_parent,  # a proxy for "did it ever JOIN?"
            "n_noop_edits": self.n_noop_edits,
            "n_restated": self.n_restated,
            "max_depth": self._max_depth(),
            "by_type": by_type,
        }

    def _max_depth(self) -> int:
        depth: dict[str, int] = {}
        for (
            node_id
        ) in self.order:  # insertion order guarantees parents come first
            parents = self.nodes[node_id].parents
            depth[node_id] = 1 + max(
                [depth.get(p, 0) for p in parents], default=0
            )
        return max(depth.values(), default=0)
