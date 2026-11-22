"""Build budgeted model context from history and graph state."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..graph import Graph
from ..serialize import (
    serialize_errors,
    serialize_flat_history,
    serialize_graph2,
)
from .ptypes import Conversation, Mode, Step, ToolSpec
from .settings import current_settings

_ACTION_EXAMPLE = '\nFor example: <commit>%s {"...": "..."}</commit>'
_DROPPED_HISTORY = (
    "<dropped>\n  %d earlier steps were dropped to stay inside the "
    "context limit. Their results are gone; the actions were:\n  "
    "%s\n</dropped>"
)

GRAPH_SHARE_CAP = 0.6
DEFAULT_BUDGET = 120_000  # characters of the variable part of the prompt

# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
_ACT_RULE = """
Every reply ends in exactly one action inside <commit>. Reason first if you need to --
a few lines above the block cost you nothing -- but never stop without an action, and
never commit two.

Finish as soon as you can. When the evidence you have answers the task, submit it. A
side condition you have tried twice to verify and cannot is not a reason to keep going:
note it and answer. Your number of actions is limited, and an unsubmitted answer scores
nothing no matter how well it was checked."""
# pylint: enable=line-too-long

# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
_BUDGET_RULE = """
Your context is limited. Once it fills up, the oldest steps of the record are dropped:
you keep a one-line note of the action that was taken, but its result is gone.
Anything you will still need later has to be somewhere that is not the dropped part of
the record."""
# pylint: enable=line-too-long

FLAT_XML_PROTOCOL = (
    _BUDGET_RULE
    + _ACT_RULE
    # Protocol text retains its original spelling and line breaks.
    # pylint: disable=line-too-long
    + """

You are shown the task and the record of what you have done, then you commit the next
action:

<commit>ACTION</commit>

Output nothing after the </commit>."""
    # pylint: enable=line-too-long
)

TREEFLOW2_PROTOCOL = (
    _ACT_RULE
    # Protocol text retains its original spelling and line breaks.
    # pylint: disable=line-too-long
    + """

You are shown two things each turn and may only write to the second.

<history> is what you did and what came back. The runtime owns it; you cannot change
it. IT IS ALSO WHAT GETS DROPPED: your context is limited, and once it fills up the
oldest steps go. You keep a one-line note of the action, but its output is gone.

<graph> is yours. It is never dropped. It is the part of your context you get to
decide the shape of, and what you put there is what you still have in fifty turns.

## The graph is yours to define

The node types, statuses and attributes below are EXAMPLES, not a schema. You may
invent any `type`, any `status`, and any extra attributes you find useful, and they
are stored and shown back to you exactly as you wrote them. If this task wants
`type="invariant" severity="high"`, or `status="blocked-on-review"`, or
`file="src/cfg.py" line="41" confidence="low"`, write that. The only fixed parts are
the `<node>` tag, the `op` attribute, and `id` / `parents`.

Kinds that tend to earn their place on engineering work -- again, examples:

  subgoal     a line of work you are pursuing; give it a status you find meaningful
  finding     something you established, with where you established it
  decision    a choice you made and the reason, so you do not relitigate it
  invariant   something that must stay true; the thing you will otherwise break
  hypothesis  a guess you intend to test; give it a status as evidence arrives
  artifact    a file or object you created or changed
  blocker     what is stopping a subgoal, so it is obvious why it stalled

## Operations

You change the graph by writing a <graph> block containing ONLY the changes -- the
same <node> tag you read, plus an `op`:

<graph>
  <node op="add"    id="s1" type="subgoal" parents="g" status="active">make config reload pick up env overrides</node>
  <node op="add"    id="f1" type="finding" parents="s1" file="src/cfg.py" line="41">load_config() reads the file last, so it wins over env</node>
  <node op="add"    id="inv1" type="invariant" parents="g" severity="high">public load_config() signature must not change</node>
  <node op="add"    id="h1" type="hypothesis" parents="f1" status="testing">the merge order is inverted only on reload, not on first load</node>
  <node op="edit"   id="h1" status="confirmed"/>
  <node op="edit"   id="f1">load_config() reads the file last (src/cfg.py:41); reload_config() has the same bug at :88</node>
  <node op="link"   id="h1" parents="s2"/>
  <node op="remove" id="f2"/>
  <node op="review" ref="7"/>
</graph>
<commit>ACTION</commit>

  add     new node. `parents="a,b"` may name several at once -- that is a JOIN, and
          it is how you say a conclusion rests on two separate lines of work.
  edit    revise content, status, parents or any attribute. The previous version is
          KEPT, not overwritten; the node's `v=` counts the revisions.
  link    attach a parent to an existing node. Use it when you realise only later
          that a finding also bears on another subgoal -- the usual case, since you
          rarely know a result matters to two threads when you first write it down.
  remove  withdraw something later evidence DISPROVED. It leaves the graph but stays
          in the version history.
  review  re-expand a step that was dropped from <history>. `ref` is the step number
          shown in <dropped>. It comes back in full for ONE turn. This is why the
          history being shed is not the same as it being lost: if you need the actual
          output of step 7 again, ask for it instead of re-running the action.

## How to use it well

- First turn: split the task into subgoals under `g`. Keep ONE `active` at a time, and
  resolve it -- done, failed, whatever word you prefer -- before moving on. Several
  active subgoals means you are chasing all of them and finishing none.
- The graph keeps things in view on purpose, which cuts both ways: an open question
  pinned there will keep asking to be answered. When a node already answers the task,
  do not let an unverifiable side condition hold the answer back -- mark that condition
  `status="unverified"` (or any word you like) and submit.
- After every result, record what you established as ONE node, naming where it came
  from (file and line, docid, command, whatever identifies it). That line is all you
  will have left once the output scrolls out.
- Record decisions and invariants as you make them. The expensive failure on long
  tasks is not forgetting a fact, it is re-deciding something you already settled, or
  breaking a constraint you established twenty turns ago and can no longer see.
- `remove` is the most expensive mistake available to you, and it does not buy you
  room: the graph is a handful of one-line nodes. Remove only what is now false.
  Something still true stays, even after you have used it. When in doubt, keep it.
- A subgoal is a line of WORK ("identify the cover designer"), not an attempt
  ("search for X with query Y"). Do not add a node to narrate the action you are about
  to take -- the action is already in <commit> and in <history>. Trying a new query
  for the same line of work is not a new subgoal; if the attempts keep failing, edit
  the existing subgoal (e.g. note what has been ruled out) instead of adding siblings.
- A finding records EVIDENCE: what a result actually said, and where (docid, file:line,
  command). "Searches have not found it yet" is not evidence; if a whole line of
  attempts came up empty, that is at most one node, updated, not one per attempt.
- Keep each node to one line. Compactness comes from writing short nodes, never from
  deleting true ones.
- `id` must be new for `add`, and must name a visible node for the others.
- Most turns change one or two nodes. An empty <graph></graph> is a fine answer when
  nothing you learned is worth carrying."""
    # pylint: enable=line-too-long
)

PROTOCOL = {
    "flat_xml": FLAT_XML_PROTOCOL,
    "treeflow2": TREEFLOW2_PROTOCOL,
}


def tool_surface(tools: list[ToolSpec]) -> str:
    """Describe the harness's tools in text."""
    if not tools:
        return (
            "Write the action exactly as the task format requires; "
            "it is passed through verbatim."
        )
    lines = [
        "Available actions. Write exactly one, as the name followed by JSON:"
    ]
    for t in tools:
        req = ", ".join(t.required)
        desc = " ".join((t.description or "").split())[:300]
        props = ", ".join(sorted(t.properties)[:12])
        lines.append(f"\n  {t.name} {{{props}}}")
        if desc:
            lines.append(f"      {desc}")
        if req:
            lines.append(f"      required: {req}")
    lines.append(_ACTION_EXAMPLE % tools[0].name)
    lines.append(
        "When no action is needed because you are giving your final "
        "answer, write the answer itself inside <commit> as plain "
        "text."
    )
    return "\n".join(lines)


# Remove output-format directives while retaining task and tool instructions;
# TREEFLOW_FORMAT_PATTERNS adds regexes separated by ||.
_DIRECTIVE_PATTERNS = [
    (
        "\\b(reply|respond|answer|output)\\b[^.\\n]{0,40}\\b(in|with|usin"
        "g)\\b[^.\\n]{0,30}\\b(this|the following|exactly "
        "this)\\b[^.\\n]{0,20}\\b(shape|format|form|template)\\b"
    ),
    (
        "\\byour (reply|response|output|answer)s? (must|should) "
        "(follow|be in|use|look like)\\b"
    ),
]
# A line of a reply template: `Thought: ...`, `Action: search {...}`. The label
# of the
# action line is remembered so the reply can be restored into it on the way
# back.
_TEMPLATE_LINE = re.compile(
    r"^\s*(thought|action|observation|final answer)\s*:", re.IGNORECASE
)
_ACTION_LABEL = re.compile(r"^\s*(action|tool call|command)\s*:", re.IGNORECASE)


@dataclass
class FormatEdit:
    """One removed output-format directive and its original line position."""

    system: str
    removed: list[str]  # every removed line, for the trace
    action_label: str | None  # e.g. "Action", if the harness's template had one


def _format_patterns() -> list[re.Pattern]:
    extra = list(current_settings().runtime.format_patterns)
    return [re.compile(p, re.IGNORECASE) for p in _DIRECTIVE_PATTERNS + extra]


def neutralize_format(system: str) -> FormatEdit:
    """Remove output-format lines and preserve all other content."""
    if not system:
        return FormatEdit(system, [], None)
    pats = _format_patterns()
    out_paras, removed, label = [], [], None
    for para in re.split(r"\n\s*\n", system):
        lines = para.split("\n")
        has_directive = any(p.search(ln) for p in pats for ln in lines)
        tpl = [ln for ln in lines if _TEMPLATE_LINE.match(ln)]
        # A bare template block (no directive) only counts when it really is
        # one: at
        # least two labelled lines with different labels, e.g. Thought + Action.
        # One
        # line of task prose that happens to start with "Action:" is not a
        # template.
        labels = {ln.split(":", 1)[0].strip().lower() for ln in tpl}
        template_block = has_directive or len(labels) >= 2
        kept = []
        for ln in lines:
            if template_block and _TEMPLATE_LINE.match(ln):
                removed.append(ln.strip())
                if label is None and _ACTION_LABEL.match(ln):
                    label = ln.split(":", 1)[0].strip()
                continue
            hit = next((m for p in pats for m in [p.search(ln)] if m), None)
            if hit:
                # Cut from the start of the directive's SENTENCE to the end of
                # the
                # line; whatever precedes it on the same line (a tool list, say)
                # stays.
                start = max(
                    ln.rfind(". ", 0, hit.start()) + 2,
                    ln.rfind("! ", 0, hit.start()) + 2,
                    ln.rfind("? ", 0, hit.start()) + 2,
                    0,
                )
                start = 0 if start == 1 else start
                removed.append(ln[start:].strip())
                ln = ln[:start].rstrip()
                if not ln:
                    continue
            kept.append(ln)
        if any(k.strip() for k in kept):
            out_paras.append("\n".join(kept))
    return FormatEdit("\n\n".join(out_paras), removed, label)


def _stub(action: str, n: int) -> str:
    return f"step {n}: {" ".join(str(action).split())[:110]}"


class ContextRewriter:
    """Renders one turn's upstream context for a given mode and budget."""

    def __init__(self, mode: Mode, budget: int = DEFAULT_BUDGET) -> None:
        """Configure the context budget and serialization mode."""
        self.mode = mode
        self.budget = budget
        self.n_dropped = 0
        self.n_graph_shed = 0
        self.n_reviewed = 0
        self.n_format_removed = 0
        self.format_removed: list[str] = []
        self.action_label: str | None = None

    # ------------------------------------------------------------------ budget

    def _visible(self, steps: list[Step], budget: int) -> list[Step]:
        if not budget:
            self.n_dropped = 0
            return steps
        out, total = [], 0
        for s in reversed(steps):
            cost = len(s.action) + len(s.observation)
            if total + cost > budget and out:
                break
            out.append(s)
            total += cost
        self.n_dropped = len(steps) - len(out)
        return list(reversed(out))

    def _dropped_block(self, steps: list[Step]) -> str:
        """Render dropped-step markers for the selected context."""
        if not self.n_dropped:
            return ""
        lines = [
            _stub(s.action, i + 1)
            for i, s in enumerate(steps[: self.n_dropped])
        ]
        return _DROPPED_HISTORY % (self.n_dropped, "\n  ".join(lines))

    def _budget_graph(self, graph: Graph, serializer, turn: int) -> str:
        text = serializer(graph)
        if not self.budget:
            return text
        cap = int(
            self.budget * (1.0 if self.mode == "treeflow" else GRAPH_SHARE_CAP)
        )
        if len(text) <= cap:
            return text
        for want_raw in (True, False):
            for node_id in list(graph.order):
                node = graph.nodes[node_id]
                if node.removed or node.type not in ("observation", "note"):
                    continue
                if want_raw and node.v > 1:
                    continue
                graph.shed(node_id, turn)
                self.n_graph_shed += 1
                text = serializer(graph)
                if len(text) <= cap:
                    return text
        return text

    # ------------------------------------------------------------------ render

    def system_prompt(self, external_system: str, tools: list[ToolSpec]) -> str:
        """External system prompt first, protocol appended."""
        edit = neutralize_format(external_system.strip())
        cleaned = edit.system
        self.n_format_removed = len(edit.removed)
        self.format_removed = edit.removed
        self.action_label = edit.action_label
        parts = [p for p in (cleaned.strip(),) if p]
        parts.append(
            "--- CONTEXT PROTOCOL (defines the reply format; the "
            "task above is unchanged) ---"
        )
        parts.append(tool_surface(tools))
        parts.append(PROTOCOL[self.mode])
        return "\n\n".join(parts)

    def _reviewed_block(
        self, steps: list[Step], pinned: set[int], visible_from: int
    ) -> str:
        """Restore requested steps with their complete observations."""
        wanted = sorted(
            i for i in pinned if 1 <= i <= len(steps) and i < visible_from
        )
        if not wanted:
            return ""
        self.n_reviewed = len(wanted)
        rendered = serialize_flat_history(
            [(steps[i - 1].action, steps[i - 1].observation) for i in wanted],
            start=0,
        )
        # Re-label with the real step numbers rather than 0..n, so a reviewed
        # step and
        # a <dropped> stub refer to the same thing.
        body = rendered.replace("<history>", "<reviewed>").replace(
            "</history>", "</reviewed>"
        )
        for pos, real in enumerate(wanted):
            body = body.replace(f'<step n="{pos}">', f'<step n="{real}">', 1)
        return body

    def user_content(
        self,
        conv: Conversation,
        graph: Graph,
        turn: int,
        last_errors: list,
        pinned: set[int] | None = None,
    ) -> str:
        """Build task, graph, and budgeted history for the next actor turn."""
        pinned = pinned or set()
        body = [f"<task>{conv.goal}</task>"]

        if self.mode == "treeflow2":
            graph_text = self._budget_graph(graph, serialize_graph2, turn)
            remaining = (
                max(0, self.budget - len(graph_text)) if self.budget else 0
            )
        else:  # flat_xml
            graph_text = ""
            remaining = self.budget

        # A reviewed step was asked for explicitly, so it is charged first and
        # the
        # scrolling tail gets what is left. Asking for everything back therefore
        # costs
        # you the recent history -- the trade is the model's to make, not a
        # loophole.
        reviewed = ""
        if pinned:
            probe = self._reviewed_block(
                conv.steps, pinned, len(conv.steps) + 1
            )
            if probe and remaining:
                remaining = max(0, remaining - len(probe))
        visible = self._visible(conv.steps, remaining)
        first_visible = len(conv.steps) - len(visible) + 1
        if pinned:
            reviewed = self._reviewed_block(conv.steps, pinned, first_visible)

        drop = self._dropped_block(conv.steps)
        if drop:
            body += ["", drop]
        if reviewed:
            body += ["", reviewed]
        if visible:
            body += [
                "",
                serialize_flat_history(
                    [(s.action, s.observation) for s in visible],
                    start=self.n_dropped + 1,
                ),
            ]
        if graph_text:
            body += ["", graph_text]

        if conv.dangling_action:
            body += ["", f"<in_progress>{conv.dangling_action}</in_progress>"]
        errors = serialize_errors(last_errors)
        if errors:
            body += ["", errors]
        # Place the output-format reminder at the end of the user turn.
        if self.mode == "treeflow2":
            body += [
                "",
                (
                    "Reply with <graph>...</graph> (only your "
                    "changes; may be empty) and then "
                    "<commit>ACTION</commit>. Do not use a "
                    "Thought:/Action: format; your reasoning, if "
                    "any, goes before the <graph> block."
                ),
            ]
        else:
            body += [
                "",
                (
                    "Reply with <commit>ACTION</commit> as the last "
                    "thing you write. Do not use a Thought:/Action: "
                    "format."
                ),
            ]
        return "\n".join(body)

    def build(
        self,
        conv: Conversation,
        graph: Graph,
        turn: int,
        tools: list[ToolSpec],
        last_errors: list,
        pinned: set[int] | None = None,
    ) -> list[dict]:
        """Build system instructions and the serialized user context."""
        return [
            {
                "role": "system",
                "content": self.system_prompt(conv.system, tools),
            },
            {
                "role": "user",
                "content": self.user_content(
                    conv, graph, turn, last_errors, pinned
                ),
            },
        ]
