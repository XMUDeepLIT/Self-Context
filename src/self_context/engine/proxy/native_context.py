"""Synthesize the effective model context ``c_t = F_t (+) G_t`` each turn.

Given the harness's raw conversation ``H_t``, the session's ``Graph``, and the
model's active fold set, ``build_native`` constructs the upstream message list:

1. Re-attaches any previously stripped ``<graph>`` blocks to assistant turns.
2. Replaces folded turns ``i in folded`` with one-message summary notes ``F_t``.
3. Applies physical-window or character-budget shedding only when ``F_t`` nears
   the safety limit, emitting one-line action stubs for dropped prefix turns.
4. Appends the static protocol to the system message (preserving prefix KV
   caching) and appends a trailing user status block containing the serialized
   working graph ``G_t``, turn directory, live context telemetry, and any
   validation errors or checkpoint cues.
"""

from __future__ import annotations

from ..graph import Graph
from ..serialize import serialize_errors, serialize_graph2
from .native_history import (
    fold_turn,
    format_turn_stub,
    restore_originals,
    serialized_size,
    split_turn_units,
    step_turn_indices,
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
    """Build upstream messages for ``self_context``: ``(messages, n_shed)``."""
    if originals:
        messages = restore_originals(messages, originals)
    head, turns = split_turn_units(messages)
    first = 1 if turns and turns[0][0].get("role") == "assistant" else 0
    folded = folded or set()
    if folded:
        notes = notes or {}
        turns = [
            [fold_turn(turn, first + idx, notes.get(first + idx, ""))]
            if first + idx in folded
            else turn
            for idx, turn in enumerate(turns)
        ]
    index = step_turn_indices(turns, first, folded)
    graph_text = (
        serialize_graph2(graph) if current_settings().graph_enabled else ""
    )
    kept, n_shed = turns, 0
    shed_warning = ""
    telemetry = self_info or {}
    if current_settings().self_managed_context:
        budget = 0
        win = telemetry.get("window") or 0
        ctx = telemetry.get("ctx_tokens") or 0
        last_chars = telemetry.get("last_chars") or 0
        reserve = telemetry.get("reserve") or 0
        if win and ctx and last_chars:
            per_char = ctx / last_chars
            # Floor the token-per-character estimate at the last unshed
            # request's ratio.
            per_char = max(per_char, telemetry.get("floor_per_char") or 0.0)
            fixed = (
                serialized_size(head)
                + len(protocol_text())
                + len(graph_text)
                + len(index)
                + 2000
            )  # dropped-turn stubs and the facts line

            def estimate_context_tokens(selected_turns: list) -> float:
                turn_messages = [
                    message for turn in selected_turns for message in turn
                ]
                return (
                    fixed + serialized_size(turn_messages)
                ) * per_char + reserve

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
            and serialized_size([msg for turn in kept for msg in turn]) > room
            and len(kept) > 1
        ):
            kept = kept[1:]
        n_shed = len(turns) - len(kept)
        # Warn before context shedding so the model can record or fold needed
        # information.
        used = serialized_size([msg for turn in kept for msg in turn])
        if (
            current_settings().warn_before_shedding
            and room
            and used > SHED_WARN_AT * room
            and len(kept) > 1
        ):
            nxt, acc = [], used
            for idx, turn in enumerate(kept[:-1]):
                if acc <= SHED_WARN_AT * room * 0.85:
                    break
                nxt.append(first + n_shed + idx)
                acc -= serialized_size(turn)
            if nxt:
                rng = f"t{nxt[0]}" + (f"-t{nxt[-1]}" if len(nxt) > 1 else "")
                shed_warning = SHED_WARNING.format(
                    pct=int(100 * used / room), rng=rng
                )

    out = [dict(msg) for msg in head]
    # Static protocol on the system prompt: identical every turn, so the prefix
    # caches.
    if out and out[0].get("role") == "system":
        out[0]["content"] = (out[0].get("content") or "") + protocol_text()
    else:
        out.insert(0, {"role": "system", "content": protocol_text().strip()})
    if n_shed:
        stubs = "\n".join(
            format_turn_stub(turn, idx + 1)
            for idx, turn in enumerate(turns[:n_shed])
        )
        out.append(
            {
                "role": "user",
                "content": f"[{n_shed} earlier turns "
                f"were dropped to stay inside the context "
                f"limit; their results are gone. The actions were:\n{stubs}]",
            }
        )
    for turn in kept:
        out.extend(turn)
    tail = (
        "Current working graph:\n" + graph_text
        if current_settings().graph_enabled
        else ""
    )
    if index:
        tail += "\n\nTurns so far:\n" + index
    if shed_warning:
        tail += "\n\n" + shed_warning
    turn_number = 1 + sum(
        1 for turn in turns if turn and turn[0].get("role") == "assistant"
    )
    if current_settings().self_managed_context:
        facts = []
        if current_settings().node_guidance == NodeGuidance.OPTIONAL_FACTS:
            facts.append(f"Turn {turn_number}.")
        if telemetry.get("window") and telemetry.get("ctx_tokens"):
            facts.append(
                f"Context: about {telemetry["ctx_tokens"]:,} tokens of the "
                f"model's {telemetry["window"]:,}-token window "
                f"({100 * telemetry["ctx_tokens"] / telemetry["window"]:.0f}%)."
            )
        if (
            current_settings().graph_enabled
            and telemetry.get("since_graph_change") is not None
        ):
            facts.append(
                f"The graph last changed {telemetry["since_graph_change"]} "
                f"turn(s) ago."
            )
        if telemetry.get("repeat_of"):
            facts.append(
                f"Your previous action was identical to "
                f"turn {telemetry["repeat_of"]}'s, "
                "so it returned the same result."
            )
        if telemetry.get("out_budget"):
            facts.append(
                f"Output tokens used on this task: "
                f"{telemetry.get("out_used", 0):,} of a "
                f"{telemetry["out_budget"]:,}-token budget."
            )
        elif current_settings().report_output_usage and telemetry.get(
            "out_used"
        ):
            facts.append(
                "Output tokens used on this task so far: "
                f"{telemetry["out_used"]:,}."
            )
        for node_id, char_len in (telemetry.get("long_nodes") or [])[:3]:
            facts.append(
                f"Node {node_id} is {char_len} characters; a node "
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
        fire = turn_number > 1 and (turn_number - 1) % CHECKPOINT_EVERY == 0
    if fire and not current_settings().graph_enabled:
        tail += (
            f"\n\nCheckpoint (turn {turn_number}): step "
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
        tail += "\n\n" + FREE_CHECKPOINT_NOTE.format(turn=turn_number)
    elif fire:
        tail += "\n\n" + CHECKPOINT_NOTE.format(
            turn=turn_number,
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
