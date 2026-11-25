# Context-Folding

The policy branches into subcontexts and returns summaries to the parent context.
BCP starts at `run_bcp.py`, with physical tool admission before native action
timing, validated CPU Pod capacity, thread-local tokenizers, and transport
receipts. Its fixed `toy_example.txt` replaces the overlapping upstream example.
Native tasks use `native_bridge_tb.py` (strict tool binding) or
`native_bridge_qc.py` (persistent MAIN continuation and auxiliary-call accounting).
Keep the adapter files together and fetch the full FoldAgent checkout for `verl`:

```sh
python scripts/vendor_baselines.py --fetch folding --destination external/FoldAgent
export SELF_CONTEXT_FOLDAGENT_PATH="$PWD/external/FoldAgent"
```

Install the checkout's dependencies and configure the bookkeeping tokenizer using
[baseline setup](../../docs/baselines.md#runtime-dependencies).
FoldAgent sources use [Apache-2.0](upstream/LICENSE).
