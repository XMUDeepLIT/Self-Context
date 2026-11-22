# Stateless Language Agents

`sla_adapter.py` coordinates Advisor and Worker sessions with compact evidence
summaries. Advisor calls contribute to model usage.
`prompts_appendixE_verbatim.txt` contains the Appendix E prompts from the
[SLA paper](https://arxiv.org/abs/2610.07625).

The adapter uses the Python standard library and runs through the policy gateway.
Select `--method sla` in [experiment commands](../../docs/running.md).
See [source and license information](../../docs/baselines.md#sources-and-licenses).
