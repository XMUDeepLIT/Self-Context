"""Assemble static Self-Context system instructions for the active policy.

``protocol_text()`` renders the deterministic instruction suffix appended to the
system prompt. Keeping this suffix turn-invariant allows upstream inference
servers (vLLM, SGLang, Anthropic, OpenAI) to reuse the system-prompt KV-cache
prefix across turns while supporting controlled ablations (e.g., ``graph-only``,
``fold-only``, ``concise_nodes``, and ``retain_disproved_nodes``).
"""

from __future__ import annotations

import re

from .native_prompts import (
    CONCISE_NODES_RULE,
    FINISH_HINT,
    FOLD_LEADS_RULE,
    FOLD_NOTE_RULE,
    FOLD_ONLY_PROTOCOL,
    LEADS_RULE,
    NATIVE_PROTOCOL,
    NODE_MAX,
    OPTIONAL_FACTS_PROTOCOL,
    ORIGINAL_FACT_RULE,
    ORIGINAL_GRAPH_EXAMPLE,
    ORIGINAL_OPERATIONS_RULE,
    ORIGINAL_REMOVAL_RULE,
    ORIGINAL_SELF_MANAGEMENT_RULE,
    REQUIRED_FACTS_EXAMPLE,
    REQUIRED_FACTS_RULE,
    RETAINED_NODES_EXAMPLE,
    RETAINED_NODES_OPERATIONS_RULE,
    RETAINED_NODES_RULE,
    SELF_RULE,
    STALLED_ACTIONS_SELF_RULE,
)
from .settings import NodeGuidance, current_settings


def _required_fact_guidance() -> bool:
    """Whether required fact guidance is selected."""
    return current_settings().node_guidance == NodeGuidance.REQUIRED_FACTS


def _optional_fact_guidance() -> bool:
    """Whether optional fact guidance is selected."""
    return current_settings().node_guidance == NodeGuidance.OPTIONAL_FACTS


def _redirect_stalled_actions() -> bool:
    """Whether stalled turns redirect actions."""
    return current_settings().redirect_stalled_actions


def out_budget() -> int:
    """Return the task-wide generated-token limit; zero disables the limit."""
    return current_settings().runtime.output_token_budget


def feat_free_review() -> bool:
    """Whether checkpoints request a free-form review."""
    return current_settings().free_checkpoint_review


def feat_terse() -> bool:
    """Whether graph guidance requests concise factual nodes."""
    return current_settings().concise_nodes


def feat_nodelete() -> bool:
    """Whether removals retain nodes marked as dead."""
    return current_settings().retain_disproved_nodes


def _verify_terminal_actions() -> bool:
    """Whether terminal actions require verification."""
    return current_settings().verify_terminal_actions


def terminal_actions() -> set[str]:
    """Return normalized action names that trigger pre-submission checks."""
    return set(current_settings().terminal_actions)


def action_name(text: str | None, tool_calls: list | None = None) -> str:
    """Return the native tool name or the final ReAct action name."""
    for call in tool_calls or []:
        name = (
            (call.get("function") or {}).get("name") or call.get("name") or ""
        ).strip()
        if name:
            return name.lower()
    matches = re.findall(
        r"^\s*Action:\s*([A-Za-z_][\w-]*)", text or "", re.MULTILINE
    )
    return matches[-1].lower() if matches else ""


def no_delete(ops: list[dict]) -> list[dict]:
    """Convert remove operations to dead-status edits when enabled."""
    if not current_settings().retain_disproved_nodes:
        return ops
    return [
        dict(op, op="edit", status="dead")
        if (op.get("op") or "").lower() == "remove"
        else op
        for op in ops
    ]


def long_nodes(ops: list[dict]) -> list[tuple[str, int]]:
    """Return nodes written this turn that exceed NODE_MAX characters."""
    out = []
    for op in ops:
        if (op.get("op") or "").lower() in ("add", "edit", "upsert"):
            char_len = len(" ".join((op.get("content") or "").split()))
            if char_len > NODE_MAX and op.get("id"):
                out.append((str(op["id"]), char_len))
    return out


def no_finish_hint() -> bool:
    """Whether the native finish instruction is omitted."""
    return current_settings().omit_finish_hint


def _protocol_text() -> str:
    """Build native instructions for the current semantic policy."""
    if not current_settings().graph_enabled:
        return FOLD_ONLY_PROTOCOL
    if current_settings().node_guidance == NodeGuidance.OPTIONAL_FACTS:
        return OPTIONAL_FACTS_PROTOCOL
    include_leads = current_settings().follow_source_leads
    include_fold_note = current_settings().fold_summary_notes
    base = NATIVE_PROTOCOL
    if current_settings().node_guidance == NodeGuidance.REQUIRED_FACTS:
        if ORIGINAL_GRAPH_EXAMPLE not in base or ORIGINAL_FACT_RULE not in base:
            raise ValueError(
                "Fact guidance requires the original protocol template"
            )
        base = base.replace(
            ORIGINAL_GRAPH_EXAMPLE, REQUIRED_FACTS_EXAMPLE
        ).replace(ORIGINAL_FACT_RULE, REQUIRED_FACTS_RULE)
    self_rule = SELF_RULE
    swaps = []
    if current_settings().concise_nodes:
        swaps.append((ORIGINAL_FACT_RULE, CONCISE_NODES_RULE))
    if current_settings().retain_disproved_nodes:
        swaps += [
            (ORIGINAL_GRAPH_EXAMPLE, RETAINED_NODES_EXAMPLE),
            (ORIGINAL_OPERATIONS_RULE, RETAINED_NODES_OPERATIONS_RULE),
            (ORIGINAL_REMOVAL_RULE, RETAINED_NODES_RULE),
        ]
    for original, replacement in swaps:
        if original not in base:
            raise ValueError(
                f"Protocol replacement target is missing: {original[:60]}"
            )
        base = base.replace(original, replacement)
    if current_settings().redirect_stalled_actions:
        if ORIGINAL_SELF_MANAGEMENT_RULE not in self_rule:
            raise ValueError(
                "Stall guidance requires the original self-context rule"
            )
        self_rule = self_rule.replace(
            ORIGINAL_SELF_MANAGEMENT_RULE, STALLED_ACTIONS_SELF_RULE
        )
    if current_settings().omit_finish_hint:
        if FINISH_HINT not in base:
            raise ValueError("Finish guidance is missing from the protocol")
        base = base.replace(FINISH_HINT, "")
    text = (
        base.replace("{leads}", LEADS_RULE if include_leads else "")
        .replace("{fold_leads}", FOLD_LEADS_RULE if include_leads else "")
        .replace(
            "{fold_note}",
            FOLD_NOTE_RULE
            if (include_fold_note or (current_settings().self_managed_context))
            else "",
        )
        .replace(
            "{self_rule}",
            self_rule if (current_settings().self_managed_context) else "",
        )
    )
    if not current_settings().folding_enabled:
        start = text.index("- The conversation is yours to edit too.")
        end = text.index("- An empty <graph>", start)
        text = text[:start] + text[end:]
        text = text.replace(
            (
                "so keep the context lean by folding what the\n  graph "
                "already holds, and reorganize the graph whenever you "
                "judge it useful"
            ),
            "so reorganize the graph whenever you judge it useful",
        )
    return text


def self_mode() -> bool:
    """Whether the actor manages history until the physical window fills."""
    return current_settings().self_managed_context


def protocol_text() -> str:
    """Describe history management and the working graph for this policy."""
    text = _protocol_text()
    if not current_settings().folding_enabled:
        start = text.find("- Fold turns")
        if start >= 0:
            end = text.find("- ", start + 2)
            text = text[:start] + (text[end:] if end >= 0 else "")
        return text
    return text + (
        "\nFold replaces each selected interaction turn (h_i, a_i, o_i) with "
        "one assistant summary note without tool calls. Retained reasoning "
        "is hidden with the assistant content. Each original turn keeps one "
        "slot. Supply a note of at most 400 characters; no summarizer is "
        "called. Without a note the placeholder says no summary was supplied. "
        "Native tool IDs must pair completely and uniquely or Fold is refused. "
        "Unfold restores the original turn from native history without "
        "reexecuting tools, subject to history availability "
        "and context budget.\n"
    )
