# Component ablations

**English** | [简体中文](zh/ablations.md)

Compare full **Self-Context** against the three Table 2 ablation variants using
Qwen3.8-27B and seeds 0, 1, and 2 across all three benchmarks. All variants run
through the unified `self_context.engine` via `ContextProfile`.

| Paper Table 2 Arm | CLI `--method` | Mode | `ContextProfile` |
|---|---|---|---|
| `Self-Context` ($\mathcal{T} + \mathcal{G}$) | `self-context` | `self_context` | `SELF_CONTEXT` |
| `w/o` $\mathcal{T}$ (without history management) | `graph-only` | `self_context` | `GRAPH_ONLY` |
| `w/o` $\mathcal{G}$ (without graph management) | `fold-only` | `self_context` | `FOLD_ONLY` |
| `w/o` $\mathcal{T}$ `and` $\mathcal{G}$ (XML `<commit>` control) | `flat-xml` | `flat_xml` | `FLAT_XML` |

- **`w/o` $\mathcal{T}$ (`graph-only`):** retains working-graph operations (`add`, `edit`, `link`, `remove`), disables `fold` / `unfold` execution, and omits history-management prompt rules.
- **`w/o` $\mathcal{G}$ (`fold-only`):** retains whole-turn `fold` / `unfold`, disables working-graph mutations, and omits serialized graph state from $c_t$.
- **`w/o` $\mathcal{T}$ `and` $\mathcal{G}$ (`flat-xml`):** removes both management components while retaining the XML `<commit>` wrapper.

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
