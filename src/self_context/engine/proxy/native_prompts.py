"""Immutable protocol payloads; preserve spelling and line breaks."""

# Frozen model-facing data: preserve payload bytes, including long lines.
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
  (or turned out useless), fold it: <node op="fold" turns="3,5"/> replaces each selected turn's assistant content, tool calls and
  tool results with one assistant summary note, keeping your context short and focused. Record what
  you need BEFORE folding.{fold_note} <node op="unfold" turns="3"/> restores the original interaction turn. The
  turn numbers are listed under the graph.{fold_leads}
- An empty <graph></graph> is fine when nothing changed.{self_rule}"""


SELF_RULE = """
- You manage this context yourself. Under the graph you see its current size against the
  model's window and how many turns ago the graph last changed. Nothing is trimmed for you
  until the window itself is about to overflow, so keep the context lean by folding what the
  graph already holds, and reorganize the graph whenever you judge it useful -- for example
  when several turns have added nothing new."""


LEADS_RULE = """
- A preview (a search snippet, a grep hit, a listing) is a lead, not evidence. When a lead
  bears on the task, open the source itself before recording a finding or moving on; note
  leads you have not opened yet as type="lead" and follow them up first."""


FOLD_LEADS_RULE = " Never fold a turn holding a lead you have not followed up."


FOLD_NOTE_RULE = (
    " Write what the folded turns showed as the fold's text, e.g. "
    '<node op="fold" turns="3">doc 14851: show\'s page, names the pet '
    "-> f2</node>; that line replaces them."
)


OPTIONAL_FACTS_PROTOCOL = """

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
- Fold turns whose results the graph now holds: <node op="fold" turns="3,5"/> replaces each selected turn
  (assistant content, tool calls and tool results) with one assistant summary note. <node op="unfold" turns="3"/> restores the original interaction turn. Turn
  numbers are listed under the graph.
- You manage this context yourself; nothing is trimmed for you until the model's window is
  about to overflow. Under the graph you see the turn number, how many turns ago the graph
  last changed, and the context size.
- Stop when you can: once the answer node satisfies every condition of the task, finish.
  When the graph has not changed for several turns, choose: finish with your best answer,
  or make ONE attempt that is genuinely different from everything tried so far."""


ORIGINAL_GRAPH_EXAMPLE = """  <node op="add" id="s1" type="subgoal" parents="g" status="active">find where the timeout is set</node>
  <node op="add" id="f1" type="finding" parents="s1" source="src/client.py:88">timeout defaults to 30s, read from CONFIG</node>
  <node op="add" id="h1" type="hypothesis" parents="f1">the retry wrapper ignores it</node>
  <node op="edit" id="s1" status="done"/>
  <node op="link" id="f1" parents="s2"/>
  <node op="remove" id="h1"/>"""


REQUIRED_FACTS_EXAMPLE = """  <node op="add" id="s1" type="subgoal" parents="g" status="active">find where the timeout is set</node>
  <node op="add" id="f1" type="finding" parents="s1" source="src/client.py:88">timeout defaults to 30s, read from CONFIG</node>
  <node op="edit" id="s1" status="done"/>
  <node op="add" id="a" type="answer" parents="f1">set CONFIG.timeout; the 30s default comes from client.py:88</node>"""


ORIGINAL_FACT_RULE = """- After a result that bears on the task, add ONE node stating what you established and
  where (file:line, command, document id, URL). Do not narrate the action you are about
  to take."""


REQUIRED_FACTS_RULE = """- After a result that bears on the task, add ONE node stating what you established and
  where (file:line, command, document id, URL). A node is a fact you have established,
  not a record of what you searched for, what you will try next or what you suspect --
  that goes in your reply, not in the graph. Remove a node only when later evidence
  disproves it."""


NODE_MAX = 200


RETAINED_NODES_EXAMPLE = """  <node op="add" id="s1" type="subgoal" parents="g">find where the timeout is set</node>
  <node op="add" id="f1" type="finding" parents="s1" source="src/client.py:88">timeout defaults to 30s, read from CONFIG</node>
  <node op="add" id="s2" type="subgoal" parents="g">check whether the retry wrapper overrides it</node>
  <node op="edit" id="s2" status="dead"/>
  <node op="add" id="a" type="answer" parents="f1">set CONFIG.timeout; the 30s default is client.py:88</node>"""


ORIGINAL_OPERATIONS_RULE = (
    "The\n  fixed parts are the <node> tag, `op` (add / edit / link / "
    "remove), `id` and `parents`."
)


RETAINED_NODES_OPERATIONS_RULE = (
    "The\n  fixed parts are the <node> tag, `op` (add / edit / link), "
    "`id` and `parents`."
)


CONCISE_NODES_RULE = """- After a result that bears on the task, add ONE node: one established fact in one line
  (about 200 characters at most) with where it came from (file:line, command, document
  id, URL). What you searched for, what you will try next and what you suspect belong in
  your reply, not in the graph."""


ORIGINAL_REMOVAL_RULE = """- `remove` only what later evidence disproved. `parents="a,b"` (or `link`) when a
  conclusion rests on two lines of work."""


RETAINED_NODES_RULE = """- Nodes are never deleted. When later evidence disproves a node, or a line of work stops
  paying off, mark it with one short edit: <node op="edit" id="s2" status="dead"/>. It
  stays in the graph so you do not try it again. `parents="a,b"` (or `link`) when a
  conclusion rests on two lines of work."""


ORIGINAL_SELF_MANAGEMENT_RULE = """and reorganize the graph whenever you judge it useful -- for example
  when several turns have added nothing new."""


STALLED_ACTIONS_SELF_RULE = """and add to the graph as you learn; when several turns
  have added nothing new, change what you do rather than rewriting the graph."""


STALLED_ACTIONS_NOTE = (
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


FREE_CHECKPOINT_NOTE = (
    "Checkpoint (turn {turn}): step back and look at the graph as a "
    "whole -- what you have established, what has not worked, what "
    "is still open -- and decide for yourself how to proceed: change "
    "the plan, the approach or the graph, or finish if the graph "
    "supports an answer. Then act."
)


FINISH_HINT = (
    "- When the graph shows the task is done, finish rather than re-checking.\n"
)


FOLD_ONLY_PROTOCOL = """\n\n--- CONVERSATION MANAGEMENT ---
You manage your conversation history. Before your normal reply, you may write a
<graph> block ONLY with fold or unfold operations, then reply exactly as instructed
above with the same format and tools. Example:
<graph><node op="fold" turns="3,5">one-line note about these results</node></graph>
Fold replaces each selected interaction turn with your summary note; Unfold restores it:
<graph><node op="unfold" turns="3"/></graph>. Turn numbers are listed below.
No working graph is maintained. Nothing is trimmed for you until the model's window is
about to overflow. You see the turn number and context size below. Finish when the task
is done; otherwise continue with a genuinely useful action."""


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
