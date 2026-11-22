# Component ablations

Compare the full method with three controls on each benchmark. Use Qwen3.8-27B
and three repetitions for the component comparison.

| Arm | CLI method | Proxy mode | `TREEFLOW_ABLATION` |
| --- | --- | --- | --- |
| Self-Context | `self-context` | `treeflow3` | unset |
| Without history management | `graph-only` | `treeflow3` | `graph_only` |
| Without graph management | `fold-only` | `treeflow3` | `fold_only` |
| Without both modules | `flat-xml` | `flat_xml` | unset |

Graph-only keeps Add, Edit, Link, and Remove, ignores Fold/Unfold effects, and
removes history-management instructions. Fold-only applies Fold/Unfold, ignores
graph updates, and omits the working graph and graph-change feedback from the
model context. The XML control uses the `flat_xml` protocol.

## Launcher

The launcher selects the appropriate modules and environment automatically:

```sh
for METHOD in self-context graph-only fold-only flat-xml; do
  self-context run --model qwen38 --benchmark bcp --method "$METHOD" --seed 0 --dry-run
done
```

Inspect the plans, then remove `--dry-run` to execute. Repeat with seeds 1 and 2
and benchmarks `tb21` and `qwenclaw`. Existing full-method and XML-control runs
can be included in the comparison without launching them again.

## Manual proxy setup

First configure the upstream and actor tokenizer as in [gateway setup](gateway.md).
For direct proxy invocation, put the ablation overlay before the shared source
in that process's `PYTHONPATH`. These are runtime flags, including
`TREEFLOW_V105`; leave them enabled as shown.

```sh
RELEASE_ROOT="$(python -m self_context.resources)"
TREEFLOW_MODE=treeflow3 TREEFLOW_ABLATION=graph_only \
TREEFLOW_V105=1 TREEFLOW_SELF=1 TREEFLOW_EVENT_CKPT=1 \
TREEFLOW_WINDOW=131072 \
PYTHONPATH="$RELEASE_ROOT/ablations/src:$RELEASE_ROOT/src" \
  python -m uvicorn self_context.gateway:create_app --factory --host 127.0.0.1 --port 8420
```

Use `fold_only` for history management alone. TB and QC use
`TREEFLOW_WINDOW=262144`; BCP also needs
its [model window gate](context-windows.md).

The overlay supplies `treeflow.proxy.native`, `pipeline`, and `react_client`;
other modules load from the shared core. For the full method, omit the overlay
path and unset `TREEFLOW_ABLATION`; for XML control, also select
`TREEFLOW_MODE=flat_xml`. Harness headers or model suffixes selecting a proxy
mode must agree with the environment.
