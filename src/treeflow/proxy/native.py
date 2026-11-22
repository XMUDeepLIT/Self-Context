"""Augment native harness messages with a model-maintained context graph."""

from __future__ import annotations

import json
import re

from ..graph import Graph
from ..parse import parse_operations
from ..serialize import serialize_errors, serialize_graph2
from .settings import NodeGuidance, current_settings

# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
NATIVE_PROTOCOL = """

--- WORKING GRAPH ---
Alongside this conversation you keep a working graph. It is shown to you at the end of
every turn and it persists even when older turns of the conversation are trimmed. It is
yours: record what you have established and the lines of work you are pursuing.

Before your normal reply, write a <graph> block holding ONLY the changes you want to
make, then reply exactly as instructed above (same format, same tools, nothing else
changes):

<graph>
  <node op="add" id="s1" type="subgoal" parents="g" status="active">find where the timeout is set</node>
  <node op="add" id="f1" type="finding" parents="s1" source="src/client.py:88">timeout defaults to 30s, read from CONFIG</node>
  <node op="add" id="h1" type="hypothesis" parents="f1">the retry wrapper ignores it</node>
  <node op="edit" id="s1" status="done"/>
  <node op="link" id="f1" parents="s2"/>
  <node op="remove" id="h1"/>
</graph>

- Types, statuses and attributes are yours to choose; the ones above are examples. The
  fixed parts are the <node> tag, `op` (add / edit / link / remove), `id` and `parents`.
- After a result that bears on the task, add ONE node stating what you established and
  where (file:line, command, document id, URL). Do not narrate the action you are about
  to take.
- Record dead ends too (what you tried and why it failed), so you do not try them again
  once the turns that showed them are gone.{leads}
- Keep one node holding your current best answer, fix or working hypothesis, and edit
  it as the evidence changes.
- `remove` only what later evidence disproved. `parents="a,b"` (or `link`) when a
  conclusion rests on two lines of work.
- When the graph shows the task is done, finish rather than re-checking.
- The conversation is yours to edit too. Once a turn's result is captured in the graph
  (or turned out useless), fold it: <node op="fold" turns="3,5"/> replaces those turns'
  results with a one-line stub, keeping your context short and focused. Record what
  you need BEFORE folding.{fold_note} <node op="unfold" turns="3"/> brings a result back. The
  turn numbers are listed under the graph.{fold_leads}
- An empty <graph></graph> is fine when nothing changed.{self_rule}"""
# pylint: enable=line-too-long

# Self mode reports context usage and repeats; only the physical window forces
# shedding.
# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
SELF_RULE = """
- You manage this context yourself. Under the graph you see its current size against the
  model's window and how many turns ago the graph last changed. Nothing is trimmed for you
  until the window itself is about to overflow, so keep the context lean by folding what the
  graph already holds, and reorganize the graph whenever you judge it useful -- for example
  when several turns have added nothing new."""
# pylint: enable=line-too-long

# TREEFLOW_LEADS adds guidance to open previewed sources before recording
# evidence.
# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
LEADS_RULE = """
- A preview (a search snippet, a grep hit, a listing) is a lead, not evidence. When a lead
  bears on the task, open the source itself before recording a finding or moving on; note
  leads you have not opened yet as type="lead" and follow them up first."""
# pylint: enable=line-too-long
FOLD_LEADS_RULE = " Never fold a turn holding a lead you have not followed up."


FOLD_NOTE_RULE = (
    " Write what the folded turns showed as the fold's text, e.g. "
    '<node op="fold" turns="3">doc 14851: show\'s page, names the pet '
    "-> f2</node>; that line replaces them."
)


# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
V103_PROTOCOL = """

--- WORKING GRAPH ---
Alongside this conversation you keep a working graph of what you have ESTABLISHED. It is
shown to you at the end of every turn and it persists even when older turns are trimmed.

Write a <graph> block before your normal reply ONLY when this turn established something,
disproved something, or changed your plan. Otherwise write no block at all and just reply.
Then reply exactly as instructed above (same format, same tools, nothing else changes).

<graph>
  <node op="add" id="f3" type="finding" parents="g" source="src/client.py:88">timeout is read from CONFIG, default 30s</node>
  <node op="add" id="a" type="answer" parents="f3">the retry wrapper ignores CONFIG's timeout</node>
</graph>

- One node = one established fact, one line, at most ~15 words, with where it came from
  (document id, file:line, command). Never narrate what you searched for or plan to try.
- Keep exactly one node of type="answer" holding your current best answer, fix or
  conclusion; edit it as the evidence changes.
- `parents="a,b"` when a fact rests on two others. `op="remove"` only for a fact that later
  evidence disproved. Ops: add / edit / remove; `op` and `id` are fixed, the rest is yours.
- A dead end worth remembering is a fact too: one line, type="deadend".
- Fold turns whose results the graph now holds: <node op="fold" turns="3,5"/> replaces those
  results with a one-line stub. <node op="unfold" turns="3"/> brings a result back. Turn
  numbers are listed under the graph.
- You manage this context yourself; nothing is trimmed for you until the model's window is
  about to overflow. Under the graph you see the turn number, how many turns ago the graph
  last changed, and the context size.
- Stop when you can: once the answer node satisfies every condition of the task, finish.
  When the graph has not changed for several turns, choose: finish with your best answer,
  or make ONE attempt that is genuinely different from everything tried so far."""
# pylint: enable=line-too-long


# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
V104_EXAMPLE_OLD = """  <node op="add" id="s1" type="subgoal" parents="g" status="active">find where the timeout is set</node>
  <node op="add" id="f1" type="finding" parents="s1" source="src/client.py:88">timeout defaults to 30s, read from CONFIG</node>
  <node op="add" id="h1" type="hypothesis" parents="f1">the retry wrapper ignores it</node>
  <node op="edit" id="s1" status="done"/>
  <node op="link" id="f1" parents="s2"/>
  <node op="remove" id="h1"/>"""
# pylint: enable=line-too-long
# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
V104_EXAMPLE_NEW = """  <node op="add" id="s1" type="subgoal" parents="g" status="active">find where the timeout is set</node>
  <node op="add" id="f1" type="finding" parents="s1" source="src/client.py:88">timeout defaults to 30s, read from CONFIG</node>
  <node op="edit" id="s1" status="done"/>
  <node op="add" id="a" type="answer" parents="f1">set CONFIG.timeout; the 30s default comes from client.py:88</node>"""
# pylint: enable=line-too-long
# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
V104_RULE_OLD = """- After a result that bears on the task, add ONE node stating what you established and
  where (file:line, command, document id, URL). Do not narrate the action you are about
  to take."""
# pylint: enable=line-too-long
# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
V104_RULE_NEW = """- After a result that bears on the task, add ONE node stating what you established and
  where (file:line, command, document id, URL). A node is a fact you have established,
  not a record of what you searched for, what you will try next or what you suspect --
  that goes in your reply, not in the graph. Remove a node only when later evidence
  disproves it."""
# pylint: enable=line-too-long


def v104() -> bool:
    """Whether required fact guidance is selected (legacy compatibility)."""
    return current_settings().node_guidance == NodeGuidance.REQUIRED_FACTS


def v103() -> bool:
    """Whether optional fact guidance is selected (legacy compatibility)."""
    return current_settings().node_guidance == NodeGuidance.OPTIONAL_FACTS


NODE_MAX = 200
# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
V106_EXAMPLE = """  <node op="add" id="s1" type="subgoal" parents="g">find where the timeout is set</node>
  <node op="add" id="f1" type="finding" parents="s1" source="src/client.py:88">timeout defaults to 30s, read from CONFIG</node>
  <node op="add" id="s2" type="subgoal" parents="g">check whether the retry wrapper overrides it</node>
  <node op="edit" id="s2" status="dead"/>
  <node op="add" id="a" type="answer" parents="f1">set CONFIG.timeout; the 30s default is client.py:88</node>"""
# pylint: enable=line-too-long
V106_FIXED_OLD = (
    "The\n  fixed parts are the <node> tag, `op` (add / edit / link / "
    "remove), `id` and `parents`."
)
V106_FIXED_NEW = (
    "The\n  fixed parts are the <node> tag, `op` (add / edit / link), "
    "`id` and `parents`."
)
# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
V106_RULE = """- After a result that bears on the task, add ONE node: one established fact in one line
  (about 200 characters at most) with where it came from (file:line, command, document
  id, URL). What you searched for, what you will try next and what you suspect belong in
  your reply, not in the graph."""
# pylint: enable=line-too-long
# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
V106_REMOVE_OLD = """- `remove` only what later evidence disproved. `parents="a,b"` (or `link`) when a
  conclusion rests on two lines of work."""
# pylint: enable=line-too-long
# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
V106_REMOVE_NEW = """- Nodes are never deleted. When later evidence disproves a node, or a line of work stops
  paying off, mark it with one short edit: <node op="edit" id="s2" status="dead"/>. It
  stays in the graph so you do not try it again. `parents="a,b"` (or `link`) when a
  conclusion rests on two lines of work."""
# pylint: enable=line-too-long
# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
V106_SELF_OLD = """and reorganize the graph whenever you judge it useful -- for example
  when several turns have added nothing new."""
# pylint: enable=line-too-long
V106_SELF_NEW = """and add to the graph as you learn; when several turns
  have added nothing new, change what you do rather than rewriting the graph."""
V106_STALL_NOTE = (
    "Your recent turns added nothing new to the graph. Do not "
    "restructure the graph -- change what you do: take an action "
    "different in kind from the recent ones (listed under the graph), or "
    "finish if the graph already supports an answer."
)


VERIFY_NOTE = (
    "Before this is submitted: check your answer against every "
    "condition stated in the task, one by one, naming the graph node "
    "or turn that establishes each. If every condition holds, reply "
    "with the same final action again. If any is unmet or "
    "unsupported, record that in the graph and continue working "
    "instead of finishing."
)


def v106() -> bool:
    """Whether stalled turns redirect actions (legacy compatibility)."""
    return current_settings().redirect_stalled_actions


FREE_CHECKPOINT_NOTE = (
    "Checkpoint (turn {turn}): step back and look at the graph as a "
    "whole -- what you have established, what has not worked, what "
    "is still open -- and decide for yourself how to proceed: change "
    "the plan, the approach or the graph, or finish if the graph "
    "supports an answer. Then act."
)


# TREEFLOW_OUT_BUDGET counts output tokens across all calls; the client enforces
# it.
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


def v106c() -> bool:
    """Whether terminal actions require verification (legacy compatibility)."""
    return current_settings().verify_terminal_actions


def terminal_actions() -> set[str]:
    """Return normalized action names that trigger pre-submission checks."""
    return set(current_settings().terminal_actions)


def action_name(text: str | None, tool_calls: list | None = None) -> str:
    """Return the native tool name or the final ReAct action name."""
    for c in tool_calls or []:
        name = (
            (c.get("function") or {}).get("name") or c.get("name") or ""
        ).strip()
        if name:
            return name.lower()
    m = re.findall(r"^\s*Action:\s*([A-Za-z_][\w-]*)", text or "", re.MULTILINE)
    return m[-1].lower() if m else ""


def no_delete(ops: list[dict]) -> list[dict]:
    """Convert remove operations to dead-status edits when enabled."""
    if not current_settings().retain_disproved_nodes:
        return ops
    return [
        dict(o, op="edit", status="dead")
        if (o.get("op") or "").lower() == "remove"
        else o
        for o in ops
    ]


def long_nodes(ops: list[dict]) -> list[tuple[str, int]]:
    """Return nodes written this turn that exceed NODE_MAX characters."""
    out = []
    for o in ops:
        if (o.get("op") or "").lower() in ("add", "edit", "upsert"):
            n = len(" ".join((o.get("content") or "").split()))
            if n > NODE_MAX and o.get("id"):
                out.append((str(o["id"]), n))
    return out


FINISH_HINT = (
    "- When the graph shows the task is done, finish rather than re-checking.\n"
)


def no_finish_hint() -> bool:
    """Whether the native finish instruction is omitted."""
    return current_settings().omit_finish_hint


# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
FOLD_ONLY_PROTOCOL = """\n\n--- CONVERSATION MANAGEMENT ---
You manage your conversation history. Before your normal reply, you may write a
<graph> block ONLY with fold or unfold operations, then reply exactly as instructed
above with the same format and tools. Example:
<graph><node op="fold" turns="3,5">one-line note about these results</node></graph>
Fold replaces the selected turns' results with your one-line note; unfold restores them:
<graph><node op="unfold" turns="3"/></graph>. Turn numbers are listed below.
No working graph is maintained. Nothing is trimmed for you until the model's window is
about to overflow. You see the turn number and context size below. Finish when the task
is done; otherwise continue with a genuinely useful action."""
# pylint: enable=line-too-long


def protocol_text() -> str:
    """Build native instructions for the current semantic policy."""
    if not current_settings().graph_enabled:
        return FOLD_ONLY_PROTOCOL
    if current_settings().node_guidance == NodeGuidance.OPTIONAL_FACTS:
        return V103_PROTOCOL
    include_leads = current_settings().follow_source_leads
    include_fold_note = current_settings().folded_result_notes
    base = NATIVE_PROTOCOL
    if current_settings().node_guidance == NodeGuidance.REQUIRED_FACTS:
        if V104_EXAMPLE_OLD not in base or V104_RULE_OLD not in base:
            raise ValueError(
                "Fact guidance requires the original protocol template"
            )
        base = base.replace(V104_EXAMPLE_OLD, V104_EXAMPLE_NEW).replace(
            V104_RULE_OLD, V104_RULE_NEW
        )
    self_rule = SELF_RULE
    swaps = []
    if current_settings().concise_nodes:
        swaps.append((V104_RULE_OLD, V106_RULE))
    if current_settings().retain_disproved_nodes:
        swaps += [
            (V104_EXAMPLE_OLD, V106_EXAMPLE),
            (V106_FIXED_OLD, V106_FIXED_NEW),
            (V106_REMOVE_OLD, V106_REMOVE_NEW),
        ]
    for original, replacement in swaps:
        if original not in base:
            raise ValueError(
                f"Protocol replacement target is missing: {original[:60]}"
            )
        base = base.replace(original, replacement)
    if current_settings().redirect_stalled_actions:
        if V106_SELF_OLD not in self_rule:
            raise ValueError(
                "Stall guidance requires the original self-context rule"
            )
        self_rule = self_rule.replace(V106_SELF_OLD, V106_SELF_NEW)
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


WINDOW_SAFETY = (
    0.95  # self mode: drop oldest turns only above this share of the window
)
WINDOW_TARGET = 0.85  # ... and then down to this share

_GRAPH_BLOCK = re.compile(
    r"<graph\b[^>]*>.*?(</graph>|$)", re.DOTALL | re.IGNORECASE
)
_GRAPH_OPEN = re.compile(r"<graph\b[^>]*>", re.IGNORECASE)
_GRAPH_CLOSE = re.compile(r"</graph>", re.IGNORECASE)
# End unclosed graph blocks at tool-call markup or an Action line.
_UNCLOSED_END = re.compile(
    r"</?tool_call>|<parameter=|<function=|</function>|</parameter>"
    r"|^\s*Action:",
    re.MULTILINE,
)
_OP_ELEM = re.compile(
    (
        "<(?:node|add|edit|remove)\\b[^>]*?(?:/>|>.*?</(?:node|add|edit|re"
        "move|link|review)>)"
    ),
    re.DOTALL | re.IGNORECASE,
)
_OP_OPEN = re.compile(r"<(?:node|add|edit|remove)\b", re.IGNORECASE)


def graph_spans(text: str) -> list[tuple[int, int, str, bool]]:
    """Every <graph> block in order: (start, end, body, closed)."""
    text = text or ""
    spans, pos = [], 0
    while True:
        m = _GRAPH_OPEN.search(text, pos)
        if not m:
            break
        c = _GRAPH_CLOSE.search(text, m.end())
        if c:
            spans.append((m.start(), c.end(), text[m.end() : c.start()], True))
            pos = c.end()
            continue
        e = _UNCLOSED_END.search(text, m.end())
        if e:
            end = e.start()
            # text between the last complete op element and the marker (e.g. a
            # Thought
            # line) is the reply, not the block -- unless an op element is still
            # open there
            last = None
            for last in _OP_ELEM.finditer(text, m.end(), end):
                pass
            if last is not None and not _OP_OPEN.search(text, last.end(), end):
                end = last.end()
        else:  # `$` also matches immediately before a final newline
            end = (
                len(text) - 1
                if text.endswith("\n") and len(text) - 1 >= m.end()
                else len(text)
            )
        spans.append((m.start(), end, text[m.end() : end], False))
        break
    return spans


# Strip bare operation elements as well as graph-wrapped operations from
# replies.
_BARE_OP = re.compile(
    r"[ \t]*<node\b[^>]*\bop\s*=[^>]*?(?:/>|>.*?</node>)[ \t]*\n?",
    re.DOTALL | re.IGNORECASE,
)


def strip_graph_block(text: str) -> str:
    """Remove operation blocks and preserve the harness reply."""
    text = text or ""
    spans = graph_spans(text)
    if not spans and "</graph" not in text.lower():
        return _BARE_OP.sub("", text).lstrip("\n")
    out, pos = [], 0
    for s, e, _, _ in spans:
        out.append(text[pos:s])
        pos = e
    out.append(text[pos:])
    return _BARE_OP.sub("", _GRAPH_CLOSE.sub("", "".join(out))).lstrip("\n")


def graph_block_text(text: str) -> str:
    """Return graph blocks verbatim for the uncapped reply archive."""
    text = text or ""
    return "\n".join(text[s:e] for s, e, _, _ in graph_spans(text)).strip()


def parse_graph_ops(text: str) -> list[dict]:
    """Parse operations from every graph block in order."""
    spans = graph_spans(text or "")
    if len(spans) <= 1 or "<operations" in (text or "").lower():
        return parse_operations(text)
    ops: list[dict] = []
    for _, _, body, _ in spans:
        ops += parse_operations("<graph>" + body + "</graph>")
    return ops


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


REPEAT_NOTE = (
    "Your previous turn (turn {k}) ran exactly this action, and its "
    "result is in the conversation above; running it again returns the "
    "same result. Record in the graph what that result showed (or that "
    "it was a dead end), then choose a different action."
)


REPEAT_NOTE_EARLIER = (
    "Turn {k} already ran exactly this action; its result is in the "
    "conversation above (or summarised in the graph). If nothing it "
    "depends on has changed since, it will return the same result. If "
    "you still need it -- e.g. something changed -- reply with it again; "
    "otherwise record what turn {k} showed and choose a different action."
)


CHECKPOINT_EVERY = 6
CHECKPOINT_NOTE = (
    "Checkpoint (turn {turn}): before acting, review the graph as a "
    "whole. {lead_first}Put each finding under the subgoal it "
    "serves, mark lines of work that have stopped paying off "
    '(status="dead" or a dead-end node), and keep one node of '
    'type="plan" listing the two or three most promising next steps, '
    "best first -- prefer testing a specific candidate over another "
    "broad attempt. Then act on the first step."
)
# Periodic graph reviews depend on turn count.


STALL_TURNS = 3
CHECKPOINT_MAX = 8
STALL_NOTE = (
    "Your last turns added nothing new. Do not repeat the same kind "
    "of attempt: either write two different approaches as plan steps "
    "and take the first, or give your best answer now if the graph "
    "supports it."
)

SHED_WARN_AT = 0.85
SHED_WARNING = (
    "Context is at {pct}% of its limit. When the limit is reached "
    "the OLDEST turns are dropped first -- {rng} will go next, and "
    "their results will be gone. Before that happens, record in the "
    "graph anything from those turns you still need (or fold them "
    "yourself)."
)

FOLD_KEEP = (
    300  # a result this short is left whole: folding it would save nothing
)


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


def _fold_message(m: dict, k: int, note: str = "", force: bool = False) -> dict:
    c = m.get("content")
    text = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
    if (
        not text
        or (len(text) <= FOLD_KEEP and not force)
        or (force and len(text) <= 80)
    ):
        return m
    if note:
        stub = (
            text[:60].rstrip() + f" ... [turn {k} folded by you: {note} | "
            f'{len(text):,} chars; unfold with <node op="unfold" turns="{k}"/>]'
        )
        return dict(m, content=stub)
    # Keep the head (e.g. "Observation:" or a short user instruction) so nothing
    # the
    # harness's user said is lost outright; drop the bulk.
    stub = (
        text[:160].rstrip() + f" ... [rest of turn {k}'s result folded by you; "
        f'{len(text):,} chars; unfold with <node op="unfold" turns="{k}"/>]'
    )
    return dict(m, content=stub)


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
    """Upstream messages for treeflow3. Returns (messages, n_turns_shed)."""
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
        tail += "\n\n" + V106_STALL_NOTE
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
