"""Native history: extracted engine implementation."""

from __future__ import annotations

import json
import re

HISTORY_SCHEMA = "whole-turn-v1"

ORIGINAL_MAX_CHARS = 100_000  # a stored original longer than this is a runaway


def originals_key(
    content: str | None, tool_calls: list[dict] | None = None
) -> str:
    """Key of a stored original: the stripped text the harness stores."""
    key = (content or "").strip()
    if key or not tool_calls:
        return key
    ids = [(c or {}).get("id") for c in tool_calls]
    if all(ids):
        return "\x00calls:" + ",".join(ids)
    return "\x00calls:" + (action_signature(None, tool_calls) or "")


def _units(messages: list[dict]) -> tuple[list[dict], list[list[dict]]]:
    """Split into (head, turns)."""
    head, i = [], 0
    while i < len(messages) and messages[i].get("role") == "system":
        head.append(messages[i])
        i += 1
    if i < len(messages) and messages[i].get("role") == "user":
        head.append(messages[i])
        i += 1
    turns: list[list[dict]] = []
    for m in messages[i:]:
        if m.get("role") == "assistant" or not turns:
            turns.append([m])
        else:
            turns[-1].append(m)
    return head, turns


def _size(msgs: list[dict]) -> int:
    return sum(
        len(json.dumps(m.get("content"), ensure_ascii=False))
        + len(json.dumps(m.get("tool_calls") or "", ensure_ascii=False))
        for m in msgs
    )


def _turn_stub(turn: list[dict], n: int) -> str:
    a = turn[0]
    calls = a.get("tool_calls") or []
    if calls:
        fn = (calls[0] or {}).get("function") or {}
        what = f"{fn.get("name", "")} {fn.get("arguments", "")}"
    else:
        what = (a.get("content") or "").strip().splitlines()[-1:] or [""]
        what = what[0]
    return f"turn {n}: {" ".join(str(what).split())[:110]}"


def _canon_args(args) -> str:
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
        fns = [(c or {}).get("function") or {} for c in tool_calls]
        return " | ".join(
            f"{f.get("name", "")} {_canon_args(f.get("arguments", ""))}"
            for f in fns
        )
    m = list(re.finditer(r"^\s*Action:\s*(.+)$", text or "", re.MULTILINE))
    if not m:
        return None
    sig = m[-1].group(1).strip()
    head, _, rest = sig.partition(" ")
    return (
        f"{head} {_canon_args(rest.strip())}"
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
    prev = [m for m in messages if m.get("role") == "assistant"]
    for i in range(len(prev) - 1, -1, -1):
        if (
            action_signature(prev[i].get("content"), prev[i].get("tool_calls"))
            == sig
        ):
            return i + 1, i == len(prev) - 1
    return 0, False


def split_folds(ops: list[dict]) -> tuple[list[dict], set[int], set[int]]:
    """Separate history fold operations from working-graph operations."""
    rest, fold, unfold = [], set(), set()
    for op in ops:
        kind = (op.get("op") or "").lower()
        if kind not in ("fold", "unfold"):
            rest.append(op)
            continue
        raw = " ".join(
            str(op.get(k) or "")
            for k in ("turns", "turn", "step", "ref", "target", "id")
        )
        nums = {int(t) for t in re.findall(r"\d+", raw)}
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
            str(op.get(k) or "")
            for k in ("turns", "turn", "step", "ref", "target", "id")
        )
        for t in re.findall(r"\d+", raw):
            out[int(t)] = " ".join(op["content"].split())[:400]
    return out


def _step_index(turns: list[list[dict]], first: int, folded: set[int]) -> str:
    rows = []
    for i, t in enumerate(turns):
        k = first + i
        a = t[0]
        if a.get("role") != "assistant":
            continue
        what = _turn_stub(t, k).split(": ", 1)[-1][:90]
        rows.append(f"  t{k}{" [folded]" if k in folded else ""}: {what}")
    return "\n".join(rows)


def restore_originals(messages: list[dict], originals: dict) -> list[dict]:
    """Restore the actor replies with their original graph blocks."""
    out = []
    for m in messages:
        if m.get("role") == "assistant":
            # Ignore empty keys; replies without text are keyed by tool calls.
            key = originals_key(m.get("content"), m.get("tool_calls"))
            if key and key in originals:
                m = dict(m, content=originals[key])
        out.append(m)
    return out


def fold_turn(turn: list[dict], number: int, note: str = "") -> dict:
    """Replace one complete raw assistant unit without modifying history.

    Structured calls must have a bijection to their results. Refusing partial
    units avoids hiding an executable call or leaving orphaned results.
    """
    if not turn or turn[0].get("role") != "assistant":
        raise ValueError("Cannot Fold a non-assistant turn or task instruction")
    if any(m.get("role") in {"system", "developer"} for m in turn):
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
