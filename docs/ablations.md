# Component ablations

Compare the full method with three controls using Qwen3.8-27B and seeds 0, 1,
and 2 on each benchmark. All controls use the unified `self_context.engine`.
There is no separate source overlay or alternate import path.

| Arm | CLI method | Mode | `ContextProfile` |
|---|---|---|---|
| Self-Context | `self-context` | `self_context` | `SELF_CONTEXT` |
| Without history management | `graph-only` | `self_context` | `GRAPH_ONLY` |
| Without graph management | `fold-only` | `self_context` | `FOLD_ONLY` |
| Without both modules | `flat-xml` | `flat_xml` | `FLAT_XML` |

Graph-only keeps Add, Edit, Link and Remove, ignores Fold/Unfold effects and
removes history-management instructions. Fold-only applies Fold/Unfold, ignores
graph updates and omits graph state and graph-change feedback from model context.
Flat-XML retains the structured action protocol without either management module.

## Run controls

```sh
for METHOD in self-context graph-only fold-only flat-xml; do
  self-context run --model qwen38 --benchmark bcp --method "$METHOD" --seed 0 --dry-run
done
self-context matrix --kind ablation
python scripts/run_matrix.py --kind ablation --models qwen38 \
  --benchmarks bcp --seeds 0 --limit 1
```

Inspect the plans. Remove `--dry-run` from individual commands or add `--execute`
to the matrix script to run. Repeat with seeds 1 and 2 and benchmarks `tb21` and
`qwenclaw`; omit `--limit` for full runs. Existing full-method and XML-control
runs can be reused in the comparison without launching them again.

For your own harness, select `--method graph-only` or `--method fold-only` with
`self-context-gateway`; see [gateway](gateway.md). The launcher constructs
`ContextSettings.for_profile(ContextProfile.GRAPH_ONLY)` or
`ContextSettings.for_profile(ContextProfile.FOLD_ONLY)`. At the environment
boundary the equivalent profile values are `SELF_CONTEXT_PROFILE=graph_only`
and `SELF_CONTEXT_PROFILE=fold_only`. Profile selection controls prompt and
execution masks together; do not approximate an ablation by deleting prompt text.

The BCP policy window is 131072 tokens; TB/QC use 262144. Direct clients still
need the appropriate [model-window gate](context-windows.md). Keep tokenizer,
provider, task selection, limits and usage accounting fixed across comparisons.
