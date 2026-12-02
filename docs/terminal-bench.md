# Terminal-Bench native execution

**English** | [简体中文](zh/terminal-bench.md)

Supply the Terminal-Bench 2.1 task export (89 tasks), its trusted digest manifest and a complete prebuilt-template map. A public registry revision is not specified; use the supplied directory rather than `terminal-bench@2.1`.

For a source layout containing `task/`, `images/` and `dependency/`, export the subdirectories under `task/`. Each task needs `instruction.md`, schema-1.1 `task.toml`, `environment/` and `tests/test.sh`. Supply task runtime environment settings at launch, rather than embedding them in the export. Keep verifier tests under `tests/`; the transport removes pre-baked `/tests` before the actor starts.

Follow [AgentENV setup](agentenv.md) for Harbor 0.20.0, mini-swe-agent 2.4.6 and offline-runtime assets. CLM uses Harbor 0.16.1 in a separate environment. Templates must be built before running trials.

## Construct an installed-agent job

For complete dependency-import, installation, per-policy and host-result commands, see [native launch](native-launch.md). From the release root, after offline preparation:

```sh
python3.12 -m harnesses.native.launch \
  --profile /path/to/stage/profile.json \
  --policy acm --actor-base-url https://your-model-backend.example/v1 \
  --method-config /path/to/policy/native-mini-swe.yaml \
  --policy-payload /path/to/policy/complete-payload \
  --model Qwen3.8-27B \
  --job-name q38-acm-tb-a \
  --jobs-dir /path/to/new-results \
  --output /path/to/new-configs/q38-acm-tb-a.json \
  --harbor-python /path/to/native-venv/bin/python \
  --rounds 1
```

This writes a new JSON config and prints the launch command and required environment. Execute them together as shown in [native launch](native-launch.md#3-construct-and-execute-a-job). Before executing the printed command, export the explicit AgentENV connection/owner variables and the actor's `MSWEA_API_KEY`, `OPENAI_BASE_URL` (or `OPENAI_API_BASE`) and any policy runtime variables. No credential belongs in the method YAML, staged assets or generated job JSON. Both Qwen3.6-27B and Qwen3.8-27B are supported.

The parent CLI must apply the constructor's returned environment (`PYTHONPATH`, `AGENTENV_TEMPLATE_MAP`, `NATIVE_MINISWE_SOURCE`, `HARBOR_AGENT_OFFLINE_BUNDLE`, `NATIVE_POLICY_PAYLOAD`) to this subprocess. It must also start any required policy bridge with the policy package's launcher and explicit endpoint configuration. Policy code is not part of the sandbox transport.

For SPELL and CLM, use the actor-specific arguments in [native launch](native-launch.md). SPELL uses `harnesses.native.spell_agent:SpellTBAgent`; CLM uses `clm_harness.clm_agent.harness:ClmAgent` with `harnesses.native.agentenv16:ClmAgentEnv`. Each independent job has `n_attempts=1`. The bundled settings use 100 steps/depth, temperature 0.6, top-p 0.95, output cap 32768 and thinking enabled. For ACM, a supplied policy YAML controls the agent and sampling settings.

## Optional guest egress

Some TB tasks install system packages or download task inputs, independently of whether the model gateway is reachable. When direct guest internet access is unavailable, the operator can explicitly enable an existing HTTP proxy for **guest commands only**:

```sh
export AGENTENV_EGRESS_PROXY='http://operator-proxy.example:3128'
export NATIVE_ADVERTISE_HOST='model-gateway.example'
# Optional replacement of the default bypass list:
# export AGENTENV_EGRESS_NO_PROXY='localhost,127.0.0.1,::1,model-gateway.example'
```

Guest proxying is off unless `AGENTENV_EGRESS_PROXY` is set. Host `HTTP_PROXY`, `HTTPS_PROXY` and `NO_PROXY` do not enable it. If reusing a host proxy, copy its value before the driver clears host proxy variables. AgentENV/control API clients still connect directly.

Proxy URLs accept `http` or `https`, a host, optional port and optional trailing slash. Credentials, non-root paths, queries and fragments are rejected; validation errors do not print the value.

Both AgentENV adapters, Harbor 0.20 `AgentEnvEnvironment` and Harbor 0.16.1 `ClmAgentEnv`, merge the same defaults **before template-environment cleanup**:

- `HTTP_PROXY` / `http_proxy` and `HTTPS_PROXY` / `https_proxy` use the selected proxy.
- `NO_PROXY` / `no_proxy` default to `localhost,127.0.0.1,::1` plus `NATIVE_ADVERTISE_HOST` when set. The host's existing `NO_PROXY=*` is not inherited.
- `AGENTENV_EGRESS_NO_PROXY` explicitly replaces that bypass list, including an intentionally empty value or `*`. An explicit `*` disables proxying for clients that interpret it as an all-host bypass.
- `ALL_PROXY` / `all_proxy` are cleared to prevent a stale image SOCKS/all-proxy setting from taking over, including when template cleanup is disabled.
- Explicit per-command environment values win. Supplying one case alias also supplies its missing counterpart; if both aliases are supplied, both explicit values are preserved. Neither the caller's mapping nor the host environment is mutated.

These standard variables support clients that honor them, such as apt, curl and Python urllib. They are not a universal network tunnel: Node clients and libraries with custom networking may require their own proxy support. Existing network policy remains in force.

Model credentials are configured separately; `MODEL_API_KEY` is not forwarded by the egress helper. Use a new run/output directory when changing network configuration. These settings apply to AgentENV, not the direct-host Docker BCP CLM backend.
