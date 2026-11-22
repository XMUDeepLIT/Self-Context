# ACM-Style

`react_acm.py` runs the BCP policy; `adapter.py` binds ACM to the native harness.
For native actors, call `resources.stage_payload(destination)` and set
`NATIVE_POLICY_PAYLOAD` to the returned directory before importing the actor.
Use `policy.yaml` for actor and summarizer settings.

The sandbox needs mini-swe-agent 2.4.6 and the dependencies listed in
[baseline setup](../../docs/baselines.md#runtime-dependencies).
ACM sources use the [MIT license](LICENSE).
See [running experiments](../../docs/running.md) to select `--method acm`.
