"""Whole-turn history units, reversible Fold/Unfold, and original-reply replay.

In Self-Context, the raw harness conversation ``H_t`` is partitioned into:

- ``head``: initial ``system`` prompt(s) plus the opening ``user`` task prompt.
- ``turns``: interaction units ``(h_i, a_i, o_i)``, each anchored by an
  ``assistant`` message followed by its paired ``tool``/``user`` observations.

``fold_turn`` replaces a complete turn unit with a single non-executable
assistant summary note (verifying a strict 1-to-1 bijection between tool call
IDs and tool result IDs so orphaned calls or results can never leak).
``restore_originals`` re-attaches previously stripped ``<graph>`` blocks so
the model sees its exact prior reasoning and operations on subsequent turns.
"""

from __future__ import annotations

import json
import re

HISTORY_SCHEMA = "whole-turn-v1"

ORIGINAL_MAX_CHARS = 100_000  # a stored original longer than this is a runaway


# --- Whole-Turn Partitioning & Sizing ---


def originals_key(
    content: str | None, tool_calls: list[dict] | None = None
) -> str:
    """Key of a stored original: the stripped text the harness stores."""
    key = (content or "").strip()
    if key or not tool_calls:
        return key
    ids = [(call or {}).get("id") for call in tool_calls]
    if all(ids):
        return "\x00calls:" + ",".join(ids)
    return "\x00calls:" + (action_signature(None, tool_calls) or "")


def split_turn_units(
    messages: list[dict],
) -> tuple[list[dict], list[list[dict]]]:
    """Split a message sequence into ``(head, turns)``."""
    head, idx = [], 0
    while idx < len(messages) and messages[idx].get("role") == "system":
        head.append(messages[idx])
        idx += 1
    if idx < len(messages) and messages[idx].get("role") == "user":
        head.append(messages[idx])
        idx += 1
    turns: list[list[dict]] = []
    for msg in messages[idx:]:
        if msg.get("role") == "assistant" or not turns:
            turns.append([msg])
        else:
            turns[-1].append(msg)
    return head, turns


def serialized_size(messages: list[dict]) -> int:
    """Estimate serialized JSON character length of message contents & calls."""
    return sum(
        len(json.dumps(msg.get("content"), ensure_ascii=False))
        + len(json.dumps(msg.get("tool_calls") or "", ensure_ascii=False))
        for msg in messages
    )


def format_turn_stub(turn: list[dict], number: int) -> str:
    """Render a one-line action preview for the turn index or shed summary."""
    assistant_msg = turn[0]
    calls = assistant_msg.get("tool_calls") or []
    if calls:
        fn = (calls[0] or {}).get("function") or {}
        summary = f"{fn.get("name", "")} {fn.get("arguments", "")}"
    else:
        lines = (assistant_msg.get("content") or "").strip().splitlines()
        summary = lines[-1] if lines else ""
    return f"turn {number}: {" ".join(str(summary).split())[:110]}"


def step_turn_indices(
    turns: list[list[dict]], first: int, folded: set[int]
) -> str:
    """Render the compact ``Turns so far`` directory appended to context."""
    rows = []
    for offset, turn in enumerate(turns):
        turn_num = first + offset
        if turn[0].get("role") != "assistant":
            continue
        preview = format_turn_stub(turn, turn_num).split(": ", 1)[-1][:90]
        marker = " [folded]" if turn_num in folded else ""
        rows.append(f"  t{turn_num}{marker}: {preview}")
    return "\n".join(rows)


# --- Action Canonicalization & Repeat Detection ---


def canonicalize_tool_args(args) -> str:
    """Normalize JSON or whitespace-separated tool arguments for comparison."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return " ".join(args.split())
    return json.dumps(args, sort_keys=True, ensure_ascii=False)


def action_signature(
    text: str | None, tool_calls: list | None = None
) -> str | None:
    """Normalize the action the harness will execute, if any."""
    if tool_calls:
        functions = [(call or {}).get("function") or {} for call in tool_calls]
        return " | ".join(
            f"{fn.get("name", "")} "
            f"{canonicalize_tool_args(fn.get("arguments", ""))}"
            for fn in functions
        )
    matches = list(
        re.finditer(r"^\s*Action:\s*(.+)$", text or "", re.MULTILINE)
    )
    if not matches:
        return None
    sig = matches[-1].group(1).strip()
    head, _, rest = sig.partition(" ")
    return (
        f"{head} {canonicalize_tool_args(rest.strip())}"
        if rest.strip().startswith("{")
        else " ".join(sig.split())
    )


def find_repeat(messages: list[dict], sig: str | None) -> tuple[int, bool]:
    """Find the latest earlier assistant action matching this one.

    Returns:
        Its turn number and whether it is adjacent, or zero and False.
    """
    if not sig:
        return 0, False
    prev = [msg for msg in messages if msg.get("role") == "assistant"]
    for idx in range(len(prev) - 1, -1, -1):
        if (
            action_signature(
                prev[idx].get("content"), prev[idx].get("tool_calls")
            )
            == sig
        ):
            return idx + 1, idx == len(prev) - 1
    return 0, False


# --- Fold / Unfold Extraction & Replacement ---


def split_folds(ops: list[dict]) -> tuple[list[dict], set[int], set[int]]:
    """Separate history fold operations from working-graph operations."""
    rest, fold, unfold = [], set(), set()
    for op in ops:
        kind = (op.get("op") or "").lower()
        if kind not in ("fold", "unfold"):
            rest.append(op)
            continue
        raw = " ".join(
            str(op.get(key) or "")
            for key in ("turns", "turn", "step", "ref", "target", "id")
        )
        nums = {int(token) for token in re.findall(r"\d+", raw)}
        (fold if kind == "fold" else unfold).update(nums)
    return rest, fold, unfold


def fold_notes(ops: list[dict]) -> dict[int, str]:
    """Turn -> the model's own one-line note, from fold ops that carry text."""
    out = {}
    for op in ops:
        if (op.get("op") or "").lower() != "fold" or not (
            op.get("content") or ""
        ).strip():
            continue
        raw = " ".join(
            str(op.get(key) or "")
            for key in ("turns", "turn", "step", "ref", "target", "id")
        )
        for token in re.findall(r"\d+", raw):
            out[int(token)] = " ".join(op["content"].split())[:400]
    return out


def restore_originals(messages: list[dict], originals: dict) -> list[dict]:
    """Restore the actor replies with their original graph blocks."""
    out = []
    for msg in messages:
        if msg.get("role") == "assistant":
            # Ignore empty keys; replies without text are keyed by tool calls.
            key = originals_key(msg.get("content"), msg.get("tool_calls"))
            if key and key in originals:
                msg = dict(msg, content=originals[key])
        out.append(msg)
    return out


def fold_turn(turn: list[dict], number: int, note: str = "") -> dict:
    """Replace one complete raw assistant unit without modifying history.

    Structured calls must have a bijection to their results. Refusing partial
    units avoids hiding an executable call or leaving orphaned results.
    """
    if not turn or turn[0].get("role") != "assistant":
        raise ValueError("Cannot Fold a non-assistant turn or task instruction")
    if any(msg.get("role") in {"system", "developer"} for msg in turn):
        raise ValueError(
            "Cannot Fold a turn containing system or developer instructions"
        )
    calls = turn[0].get("tool_calls") or []
    ids = [call.get("id") for call in calls]
    results = [
        message.get("tool_call_id")
        for message in turn[1:]
        if message.get("role") == "tool"
    ]
    if (
        any(not isinstance(key, str) or not key for key in ids + results)
        or len(ids) != len(set(ids))
        or len(results) != len(set(results))
        or set(ids) != set(results)
    ):
        raise ValueError(
            "Whole-turn Fold requires complete, uniquely paired "
            "tool calls/results"
        )
    summary = " ".join(str(note or "").split())[:400]
    if not summary:
        summary = (
            "No summary supplied; consult the working graph "
            "or unfold this turn."
        )
    return {
        "role": "assistant",
        "content": (
            f"[Turn {number} folded by you] {summary} "
            "[Original assistant text, reasoning, tool calls and "
            "observations hidden. "
            f'Restore with <node op="unfold" turns="{number}"/>.]'
        ),
    }


# Backward-compatible aliases retained for internal callers and tests.
# pylint: disable=invalid-name
_units = split_turn_units
_size = serialized_size
_turn_stub = format_turn_stub
_canon_args = canonicalize_tool_args
_step_index = step_turn_indices
# pylint: enable=invalid-name
