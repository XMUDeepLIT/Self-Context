# Extension ideas

**English** | [简体中文](zh/extensions.md)

The following proposals are starting points for experiments. Keep each change in
a separate configuration and compare it with the standard Self-Context setup.

## Fold timing

Add a token-occupancy trigger to the fold instructions. Compare fixed triggers at
50%, 70%, and 85% of the context window with model-selected timing. Measure task
score, input tokens, restored interaction turns, and total calls.

## Source-linked findings

Add a source-turn field to finding nodes. Resolve node-based unfold requests
to those recorded turns. Compare this with explicit turn-index retrieval using
task score, retrieval calls, and subsequent use of restored interaction turns.

## Shared findings

Prompt the model to check for existing findings before adding a duplicate and
link shared evidence to related subgoals. Measure node count, duplicate text,
graph tokens, and task score. Test the role of multiple parents in a separate
configuration.

## Withdrawal reasons

Use editable node attributes and version history to retain short reasons for
withdrawing hypotheses. Compare repeated failed actions and task score with and
without these reasons in the working graph, using the same call budget.

## Graph/history allocation

Compare fixed graph-space caps with a model-selected cap from the same set.
Charge graph and history against one context allowance. Measure score, graph
size, discarded interaction turns, and total input tokens.

## Study design

Start with one extension, model, and benchmark. Use the same tasks and budgets,
run three seeds, and report task metrics and additional cost across successes
and failures.
