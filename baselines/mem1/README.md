# MEM1

`controllers.py` implements an inference-time memory policy using the initial
prompt, latest response, and newest tool observations. `run_bcp.py` runs BCP;
`native_bridge.py` connects the policy to TB/QC. Policy calls share the call budget.

The directory includes MEM1 inference sources and the shared SelfCompact
policy-loading dependencies. Runtime requires `httpx`, `transformers`, and the
configured actor tokenizer; see [baseline setup](../../docs/baselines.md).
MEM1 uses [MIT](official/mem1_public/LICENSE); the shared dependency has its own
[license](official/selfcompact/LICENSE) and [notice](official/selfcompact/NOTICE).
Select `--method mem1` in [experiment commands](../../docs/running.md).
