"""SLA (Stateless Language Agents, arXiv 2610.07625) reproduced as a proxy arm.

The official repository (github.com/Alex-q-z/stateless-language-agents, commit
1271183,
2026-10-05; cloned in ./official_repo) contains only the preprint -- no code has
been
released. This adapter therefore follows the paper text and the Appendix E
prompts
(./prompts_appendixE_verbatim.txt) as closely as a different task allows. Every
place where
the paper's design had to be mapped onto a single-trajectory search harness is
marked
"MAPPING".

Paper (sec. 3, 3.1, 3.2, B.1):
  * The harness owns the research state: a full chronological record of
experiments and
    outcomes, each Worker's local candidate, and the global best.
  * Each Advisor epoch and each Worker trial is one invocation in a NEW session;
only what
    the harness records carries over.
  * Advisor context: task specification + current global best + harness-built
evidence
    summary (recent attempts, outcomes grouped by search direction, Worker
status, recent
    progress). It never reads the full chronological record.
  * Advisor output (Appendix E, SOL-ExecBench contract): ## STATE, ## REGISTRY,
    ## DIRECTIVES, ## PROPOSALS with one ### workerN section (REGIME +
PROPOSAL).
  * Worker context: task specification + its assignment + its retained candidate
+ compact
    local feedback (previous trial's status and outcome). No access to the full
history.
  * Defaults: W = 3 Workers, three local trials per Worker per Advisor epoch.

MAPPING:
  * W = 1 (one harness = one trajectory). The paper evaluates W in {1, 3, 7,
15}.
  * One Worker trial = one harness turn (one experiment: a tool call and its
result).
  * Three trials per epoch (paper default). The Advisor runs before the first
trial and then
    after every three trials.
  * "Measured outcome" = the tool result; "global best" = the best candidate
answer the
    Advisor's STATE reports (QA has no scalar evaluator inside the trajectory).
  * Local feedback = this epoch's earlier trials of the lane (at most two),
shown as the
    harness's own messages so the Worker keeps the harness's reply format.

Token accounting: Advisor calls are real upstream calls and are charged to the
harness turn
that triggers them, under the same rule as every other arm (sum of all upstream
calls).
"""

from __future__ import annotations

import json
import re

TRIALS_PER_EPOCH = 3
OUTCOME_CHARS = 500  # per attempt in the harness-built evidence summary
REPORT_CHARS = 600  # the Worker's own report (its reasoning text) per attempt

# Adapted from the FrontierSWE / SOL-ExecBench Advisor prompts (Appendix E):
# role, iteration
# procedure, comparison discipline, strategy diversity and the exact output
# contract are
# kept; benchmark-specific build/kernel rules are replaced by the search task's.
ADVISOR_PROMPT = """[RESEARCH ADVISOR]
Role.
You are the PI for an iterative research loop. A worker agent runs experiments (tool calls) \
on the task below; SLA records every experiment and its outcome. You are not the worker. You \
never call tools yourself. Your product is high-leverage steering: diagnose where the run is \
and direct the worker toward the next highest-value step.

Problem specification.
{task}

Each iteration.
1. Use the current SLA frontier context supplied with this epoch. In reset mode it is \
authoritative; it is the complete evidence set.
2. Synthesize -- produce a STATE: the best candidate so far and its evidence, what has been \
established, and the most informative failures.
3. Give the worker one targeted proposal. Ground it in visible evidence, name what must be \
preserved, and state the observable result that would support or falsify it.

Comparison discipline.
- Judge a direction against its own prior state. A young direction is not bad merely because \
it has not produced the answer yet; never declare a direction dead after 1-2 trials.
- An uninformative or failed tool call is inconclusive evidence about a broad direction.
- Use the ledger to avoid repeating directions with strong negative evidence. Reset means \
fresh reasoning from recorded state, not amnesia.

Strategy diversity.
Maintain a small portfolio of distinct hypotheses across the run. When several independent \
directions are plausible, steer successive epochs toward meaningfully different ones instead \
of repeatedly assigning the same local step. Concentrate only when the evidence shows one \
direction dominates. When the evidence already settles the task, the proposal is to finish \
with the best candidate.

You get {trials} worker trials per epoch. The PROPOSAL must describe a coherent direction \
worth several steps, not a single tweak.

Output format.
Output exactly these four sections and nothing else. The orchestrator parses them.
## STATE
2-5 sentences: the best candidate so far (or "none yet") with its evidence, which directions \
are still producing evidence, which have flattened, and the highest-leverage next surfaces.
## REGISTRY
| regime | best_evidence | n | status |
|---|---|---:|---|
| <tag> | <short> | <#> | <maturing|promising|pruned> |
## DIRECTIVES
- AVOID: <phrase> (rationale: <=15 words)
- TRY: <phrase> (rationale: <=15 words)
## PROPOSALS
### worker0
REGIME: <short-kebab-tag>
PROPOSAL: <one coherent direction for this worker's next trials>

Tone.
Terse, declarative, no hedging. One claim per sentence. Do not pad."""

# Adapted from the FrontierSWE Worker prompt (Appendix E).
WORKER_PROMPT = (
    "\n\n[RESEARCH WORKER]\nYou are a research w"
    "orker. You receive one proposal from an "
    "advisor and pursue its goal with your to"
    "ols. First reconcile the proposal with t"
    "he evidence you can see: preserve what i"
    "s established, fix an invalid premise wh"
    "en necessary. Implement one coherent job"
    " per trial. If the proposal is impossibl"
    "e, do the closest valid equivalent; do n"
    "ot substitute an unrelated approach. You"
    "r earlier trials are not shown beyond th"
    "e local feedback below -- SLA keeps the "
    "record and the advisor has summarised it"
    ". Reply exactly in the format required a"
    "bove."
)


def _text(content) -> str:
    return (
        content
        if isinstance(content, str)
        else json.dumps(content, ensure_ascii=False)
    )


def action_line(a: dict) -> str:
    """Extract the native call or final ReAct action for the ledger."""
    calls = a.get("tool_calls") or []
    if calls:
        fn = (calls[0] or {}).get("function") or {}
        return f"{fn.get("name", "")} {fn.get("arguments", "")}"
    lines = [
        ln for ln in (a.get("content") or "").strip().splitlines() if ln.strip()
    ]
    acts = [ln for ln in lines if ln.lstrip().startswith("Action:")]
    return (acts[-1] if acts else (lines[-1] if lines else "")).strip()


def worker_report(a: dict) -> str:
    """The Worker's own account of the trial: its reply minus the action line.

    The paper's Workers end every trial with a required report (Appendix E,
    "Required final
    report") that SLA records. In a ReAct harness the reasoning text plays that
    role; the
    first version of this adapter left it out, so findings the Worker had read
    never reached
    the Advisor and every new epoch re-read the same documents.
    """
    lines = [
        ln
        for ln in (a.get("content") or "").splitlines()
        if ln.strip() and not ln.lstrip().startswith("Action:")
    ]
    rep = " ".join(" ".join(lines).split())
    return rep[:REPORT_CHARS] + (" ..." if len(rep) > REPORT_CHARS else "")


def _status(outcome: str) -> str:
    low = outcome.lower()
    if not outcome.strip():
        return "empty"
    if any(
        k in low[:200] for k in ("error", "not found", "invalid", "no results")
    ):
        return "inconclusive"
    return "ok"


def frontier_context(
    turns: list[list[dict]], first: int, regimes: dict, state: str
) -> str:
    """Summarize harness evidence and attempts grouped by regime."""
    groups: dict[str, list[str]] = {}
    for i, t in enumerate(turns):
        if not t or t[0].get("role") != "assistant":
            continue
        k = first + i
        outcome = " ".join(
            " ".join(_text(m.get("content")) for m in t[1:]).split()
        )
        status = _status(outcome)
        if len(outcome) > OUTCOME_CHARS:
            outcome = outcome[:OUTCOME_CHARS] + f" ... [{len(outcome):,} chars]"
        rep = worker_report(t[0])
        groups.setdefault(regimes.get(k, "unassigned"), []).append(
            f" "
            f" "
            f"trial "
            f"{k} "
            f"[{status}]: "
            f"{" ".join(action_line(t[0]).split())[:200]}\n"
            + (f"    worker report: {rep}\n" if rep else "")
            + f"    outcome: {outcome}"
        )
    ledger = (
        "\n".join(
            f"regime {g} ({len(v)} trials):\n" + "\n".join(v)
            for g, v in groups.items()
        )
        or "(no trials yet)"
    )
    n = sum(len(v) for v in groups.values())
    return (
        f"GLOBAL BEST / LAST STATE:\n{state or "(none yet -- first epoch)"}\n\n"
        f"RESEARCH LEDGER ({n} trials, grouped by regime):\n{ledger}"
    )


def advisor_messages(
    task: str, turns: list[list[dict]], first: int, regimes: dict, state: str
) -> list[dict]:
    """Build a fresh advisor session from the harness evidence ledger."""
    return [
        {
            "role": "system",
            "content": ADVISOR_PROMPT.format(
                task=task, trials=TRIALS_PER_EPOCH
            ),
        },
        {
            "role": "user",
            "content": "SLA frontier context for this epoch:\n\n"
            + frontier_context(turns, first, regimes, state)
            + "\n\nEmit the four sections for worker0.",
        },
    ]


def parse_advisor(text: str) -> dict:
    """Parse advisor sections with the existing proposal and state fallbacks."""
    text = text or ""

    def sec(name: str) -> str:
        m = re.search(
            rf"##\s*{name}\s*\n(.*?)(?=\n##\s*[A-Z]|\Z)", text, re.DOTALL
        )
        return m.group(1).strip() if m else ""

    props = sec("PROPOSALS")
    regime = re.search(r"REGIME:\s*([^\n]+)", props)
    proposal = re.search(r"PROPOSAL:\s*(.+)", props, re.DOTALL)
    return {
        "state": sec("STATE"),
        "directives": sec("DIRECTIVES"),
        "regime": (regime.group(1).strip() if regime else "unassigned")[:60],
        "proposal": (proposal.group(1).strip() if proposal else text.strip())[
            :2000
        ],
    }


def worker_messages(
    head: list[dict], turns: list[list[dict]], epoch_start: int, plan: dict
) -> list[dict]:
    """Build a fresh worker session with its assignment and feedback."""
    out = [dict(m) for m in head]
    if out and out[0].get("role") == "system":
        out[0]["content"] = _text(out[0].get("content")) + WORKER_PROMPT
    else:
        out.insert(0, {"role": "system", "content": WORKER_PROMPT.strip()})
    assign = (
        f"\n\n--- ASSIGNMENT FROM THE "
        f"ADVISOR ---\nREGIME: {plan.get("regime", "")}\n"
        f"PROPOSAL: {plan.get("proposal", "")}\n\nRETAINED CANDIDATE / STATE: "
        f"{plan.get("state") or "none yet"}"
    )
    if plan.get("directives"):
        assign += f"\n\nDIRECTIVES:\n{plan["directives"]}"
    for m in reversed(out):
        if m.get("role") == "user":
            m["content"] = _text(m.get("content")) + assign
            break
    for t in turns[epoch_start:]:  # local feedback: this epoch's earlier trials
        out.extend(t)
    return out
