"""Native context: extracted engine implementation."""

from __future__ import annotations

from ..graph import Graph
from ..serialize import serialize_errors, serialize_graph2
from .native_history import (
    _fold_message,
    _size,
    _step_index,
    _turn_stub,
    _units,
    restore_originals,
)
from .native_prompts import (
    CHECKPOINT_EVERY,
    CHECKPOINT_NOTE,
    FREE_CHECKPOINT_NOTE,
    SHED_WARN_AT,
    SHED_WARNING,
    STALL_NOTE,
    STALLED_ACTIONS_NOTE,
)
from .native_protocol import protocol_text
from .settings import NodeGuidance, current_settings

WINDOW_SAFETY = (
    0.95  # self mode: drop oldest turns only above this share of the window
)


WINDOW_TARGET = 0.85  # ... and then down to this share


def build_native(
    messages: list[dict],
    graph: Graph,
    budget: int,
    last_errors: list,
    originals: dict | None = None,
    folded: set | None = None,
    notes: dict | None = None,
    event_checkpoint: bool = False,
    self_info: dict | None = None,
) -> tuple[list[dict], int]:
    """Upstream messages for self_context. Returns (messages, n_turns_shed)."""
    if originals:
        messages = restore_originals(messages, originals)
    head, turns = _units(messages)
    first = 1 if turns and turns[0][0].get("role") == "assistant" else 0
    folded = folded or set()
    if folded:
        notes = notes or {}
        sm = current_settings().self_managed_context
        # Default: never the latest turn (its result is what the model is about
        # to act on).
        # Self mode: the model may fold any turn it has seen, the latest
        # included.
        turns = [
            [t[0]]
            + [
                _fold_message(m, first + i, notes.get(first + i, ""), force=sm)
                for m in t[1:]
            ]
            if first + i in folded and (sm or i < len(turns) - 1)
            else t
            for i, t in enumerate(turns)
        ]
    index = _step_index(turns, first, folded)
    graph_text = (
        serialize_graph2(graph) if current_settings().graph_enabled else ""
    )
    kept, n_shed = turns, 0
    shed_warning = ""
    si = self_info or {}
    if current_settings().self_managed_context:
        budget = 0
        win, ctx = si.get("window") or 0, si.get("ctx_tokens") or 0
        last_chars, reserve = si.get("last_chars") or 0, si.get("reserve") or 0
        if win and ctx and last_chars:
            per_char = ctx / last_chars
            # Floor the token-per-character estimate at the last unshed
            # request's ratio.
            per_char = max(per_char, si.get("floor_per_char") or 0.0)
            fixed = (
                _size(head)
                + len(protocol_text())
                + len(graph_text)
                + len(index)
                + 2000
            )  # dropped-turn stubs and the facts line

            def estimate_context_tokens(selected_turns: list) -> float:
                turn_messages = [
                    message for turn in selected_turns for message in turn
                ]
                return (fixed + _size(turn_messages)) * per_char + reserve

            if estimate_context_tokens(kept) > WINDOW_SAFETY * win:
                while (
                    len(kept) > 1
                    and estimate_context_tokens(kept) > WINDOW_TARGET * win
                ):
                    kept = kept[1:]
                n_shed = len(turns) - len(kept)
    if budget:
        room = max(0, budget - len(graph_text))
        while (
            kept
            and _size([m for t in kept for m in t]) > room
            and len(kept) > 1
        ):
            kept = kept[1:]
        n_shed = len(turns) - len(kept)
        # Warn before context shedding so the model can record or fold needed
        # information.
        used = _size([m for t in kept for m in t])
        if (
            current_settings().warn_before_shedding
            and room
            and used > SHED_WARN_AT * room
            and len(kept) > 1
        ):
            nxt, acc = [], used
            for i, t in enumerate(kept[:-1]):
                if acc <= SHED_WARN_AT * room * 0.85:
                    break
                nxt.append(first + n_shed + i)
                acc -= _size(t)
            if nxt:
                rng = f"t{nxt[0]}" + (f"-t{nxt[-1]}" if len(nxt) > 1 else "")
                shed_warning = SHED_WARNING.format(
                    pct=int(100 * used / room), rng=rng
                )

    out = [dict(m) for m in head]
    # Static protocol on the system prompt: identical every turn, so the prefix
    # caches.
    if out and out[0].get("role") == "system":
        out[0]["content"] = (out[0].get("content") or "") + protocol_text()
    else:
        out.insert(0, {"role": "system", "content": protocol_text().strip()})
    if n_shed:
        stubs = "\n".join(
            _turn_stub(t, i + 1) for i, t in enumerate(turns[:n_shed])
        )
        out.append(
            {
                "role": "user",
                "content": f"[{n_shed} earlier turns "
                f"were dropped to stay inside the context "
                f"limit; their results are gone. The actions were:\n{stubs}]",
            }
        )
    for t in kept:
        out.extend(t)
    tail = (
        "Current working graph:\n" + graph_text
        if current_settings().graph_enabled
        else ""
    )
    if index:
        tail += "\n\nTurns so far:\n" + index
    if shed_warning:
        tail += "\n\n" + shed_warning
    turn = 1 + sum(1 for t in turns if t and t[0].get("role") == "assistant")
    if current_settings().self_managed_context:
        facts = []
        if current_settings().node_guidance == NodeGuidance.OPTIONAL_FACTS:
            facts.append(f"Turn {turn}.")
        if si.get("window") and si.get("ctx_tokens"):
            facts.append(
                f"Context: about {si["ctx_tokens"]:,} tokens of the model's "
                f"{si["window"]:,}-token window "
                f"({100 * si["ctx_tokens"] / si["window"]:.0f}%)."
            )
        if (
            current_settings().graph_enabled
            and si.get("since_graph_change") is not None
        ):
            facts.append(
                f"The graph last changed {si["since_graph_change"]} "
                f"turn(s) ago."
            )
        if si.get("repeat_of"):
            facts.append(
                f"Your previous action was identical to "
                f"turn {si["repeat_of"]}'s, "
                "so it returned the same result."
            )
        if si.get("out_budget"):
            facts.append(
                f"Output tokens used on this task: "
                f"{si.get("out_used", 0):,} of a "
                f"{si["out_budget"]:,}-token budget."
            )
        elif current_settings().report_output_usage and si.get("out_used"):
            facts.append(
                f"Output tokens used on this task so far: {si["out_used"]:,}."
            )
        for nid, n in (si.get("long_nodes") or [])[:3]:
            facts.append(
                f"Node {nid} is {n} characters; a node "
                f"holds one fact in one line."
            )
        if facts:
            tail += "\n\n" + " ".join(facts)

        fire = (
            event_checkpoint
            if current_settings().self_context_checkpoints
            else False
        )
    elif current_settings().event_checkpoints:
        fire = event_checkpoint
    else:
        fire = turn > 1 and (turn - 1) % CHECKPOINT_EVERY == 0
    if fire and not current_settings().graph_enabled:
        tail += (
            f"\n\nCheckpoint (turn {turn}): step "
            f"back, review progress, and decide whether to continue or finish."
        )
    elif (
        fire
        and (current_settings().redirect_stalled_actions)
        and (current_settings().self_managed_context)
    ):
        tail += "\n\n" + STALLED_ACTIONS_NOTE
    elif (
        fire
        and (current_settings().free_checkpoint_review)
        and (current_settings().self_managed_context)
    ):
        tail += "\n\n" + FREE_CHECKPOINT_NOTE.format(turn=turn)
    elif fire:
        tail += "\n\n" + CHECKPOINT_NOTE.format(
            turn=turn,
            lead_first=(
                "Follow up any open lead first. "
                if current_settings().follow_source_leads
                else ""
            ),
        )
        if event_checkpoint and current_settings().event_checkpoints:
            tail += " " + STALL_NOTE
    errors = serialize_errors(last_errors)
    if errors:
        tail += "\n\n" + errors
    if not current_settings().graph_enabled:
        tail += (
            "\n\nIf useful, write fold or unfold operations first; then "
            "reply exactly as instructed."
        )
    else:
        tail += (
            (
                "\n\nIf this turn established something, write your "
                "<graph> changes first; otherwise write no block. Then "
                "reply exactly as instructed."
            )
            if (current_settings().node_guidance == NodeGuidance.OPTIONAL_FACTS)
            else (
                "\n\nWrite your <graph> changes first, then reply "
                "exactly as instructed."
            )
        )
    out.append({"role": "user", "content": tail})
    return out, n_shed
