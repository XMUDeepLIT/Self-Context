# Self-Compacting

The controller probes whether context can be compacted, then replaces history
with a model-generated summary. Probe and summary calls share the call budget.
`run_bcp.py` runs BCP; `native_bridge.py` connects the policy to TB/QC.
`adapters/` supplies the OpenClaw integration.

Runtime requires `httpx`, `transformers`, and the configured actor tokenizer.
Keep the bundled SelfCompact and MEM1 helper sources together; see
[baseline setup](../../docs/baselines.md) for dependencies and policy settings.
SelfCompact uses [MIT](official/selfcompact/LICENSE); retain its
[NOTICE](official/selfcompact/NOTICE) and the [MEM1 license](official/mem1_public/LICENSE).
Select `--method self-compacting` in [experiment commands](../../docs/running.md).
