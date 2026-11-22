# Context-Folding

The policy branches into subcontexts and returns summaries to the parent context.
BCP starts at `run_bcp_v8_pod.py`; native tasks use the TB/QC bridge modules.
Keep the adapter files together and fetch the full FoldAgent checkout for `verl`:

```sh
python scripts/vendor_baselines.py --fetch folding --destination external/FoldAgent
export SELF_CONTEXT_FOLDAGENT_PATH="$PWD/external/FoldAgent"
```

Install the checkout's dependencies and configure the bookkeeping tokenizer using
[baseline setup](../../docs/baselines.md#runtime-dependencies).
FoldAgent sources use [Apache-2.0](upstream/LICENSE).
