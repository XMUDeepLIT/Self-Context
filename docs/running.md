# Running experiments

**English** | [简体中文](zh/running.md)

Use Python 3.12. Models are `qwen36` (Qwen3.6-27B) and `qwen38` (Qwen3.8-27B).
Benchmarks are `bcp` (830 tasks), `tb21` (89), and `qwenclaw` (100).

## Preflight

Run `self-context doctor` before preparing a reproduction. Select
`--benchmark bcp`, `--benchmark tb21` or `--benchmark qwenclaw` for benchmark-specific
checks; add `--live` only for explicit read-only service probes. Doctor does not
install dependencies, write profiles, start sandboxes or launch experiments.

## Configure paths and endpoints

For a source installation, set `SELF_CONTEXT_ROOT` to the source directory.
For a wheel, leave it unset. Download models and prepare datasets first using
[models](models.md) and [datasets](datasets.md).

```sh
export MODEL_DIR=/path/to/local/models/Qwen
export DATA_DIR=/path/to/prepared/data
export OUTPUT_DIR=/path/to/new/results
export MODEL_BASE_URL=http://model-server:8000/v1
export MODEL_API_KEY=EMPTY
export JUDGE_BASE_URL=http://judge-server:8000/v1
export JUDGE_MODEL=Qwen3.8-27B
RELEASE_ROOT="$(python -m self_context.resources)"
```

Supply real model and judge credentials privately when required. API bases end
in `/v1`. Actor tokenizer paths are
`$MODEL_DIR/{Qwen3.6-27B,Qwen3.8-27B}-FP8`; BCP also requires
`$MODEL_DIR/Qwen3-8B` and `$DATA_DIR/bcp/build`.

## Select a run

```sh
MODEL=qwen38
BENCHMARK=bcp
SEED=0
self-context run --model "$MODEL" --benchmark "$BENCHMARK" \
  --method self-context --seed "$SEED" --limit 2 --dry-run
```

Dry-run inspects commands and missing resources without starting processes or
creating outputs. Remove `--dry-run` for a two-task smoke run; omit `--limit` for
the full benchmark. Use seeds 0, 1, and 2 for three independent repetitions.
Choose a new output location for each run; existing outputs are rejected and
there is no implicit resume or infrastructure retry.

| Method | `--method` | Additional setup |
| --- | --- | --- |
| Self-Context | `self-context` | Bundled gateway and adapters |
| Vanilla Harness | `vanilla` | Bundled gateway and adapters |
| SLA | `sla` | Bundled gateway and adapters |
| CLM | `clm` | `SELF_CONTEXT_CLM_PATH`, `CLM_PYTHON`, Harbor 0.16.1 profile |
| Spell | `spell` | `SPELL_BUNDLE`, `SPELL_RUNTIME_ROOT` for BCP; `SELF_CONTEXT_SHIM/musl_shim.sh` for native actors |
| ACM | `acm` | Bundled controller and `benchmarks/baselines/acm/policy.yaml` |
| Context-Folding | `context-folding` | `SELF_CONTEXT_FOLDAGENT_PATH`, `SELF_CONTEXT_FOLDING_BOOKKEEPING_TOKENIZER`; BCP also needs `FOLD_CPU_REQUEST`, `FOLD_TOOL_WORKERS` |
| Self-Compact | `self-compacting` | Source inputs in its baseline manifest |
| Mem1 | `mem1` | Source inputs in its baseline manifest |
| `w/o` $\mathcal{T}$ | `graph-only` | Unified engine context profile (without history management) |
| `w/o` $\mathcal{G}$ | `fold-only` | Unified engine context profile (without graph management) |
| `w/o` $\mathcal{T}$ `and` $\mathcal{G}$ | `flat-xml` | Unified engine context profile (XML `<commit>` control) |

See [baseline setup](baselines.md) for input preparation and
[ablations](ablations.md) for the component controls.

## BCP limits and routing

| Actor | Limits |
| --- | --- |
| Vanilla Harness / Self-Context / ACM | 30 actor turns; 1,024 reply tokens |
| Context-Folding | 36 model calls; 30 external calls |
| Self-Compact / Mem1 | 100 total calls including policy calls |
| Spell | Depth 31 (30 chained model calls); 4,096 reply tokens; one pass |
| CLM | 30 steps; 28,672-token context budget; 4,096 reply tokens; thinking disabled |

The plan reports complete limits. Each BCP run uses one 131,072-token model gate,
including for direct baselines and SPELL. `POLICY_PROXY_PORT` and `BCP_GATE_PORT`
select fixed ports; otherwise the launcher allocates them. SPELL's config tree
is staged beside its run-owned launcher so relative prompt paths resolve.

## BCP CLM with host Docker

BCP CLM uses direct host Docker with host networking, Harbor 0.16.1, and the
`python:3.13-slim` image. Install Docker CLI and Compose, select the local
Unix-socket daemon, and cache the image. TB and QC use AgentENV instead.

Prepare a new profile:

```sh
export BCP_SEARCH_URL=http://127.0.0.1:18490
export CLM_PYTHON=/path/to/clm-runtime/bin/python
export SELF_CONTEXT_CLM_PATH=/path/to/pinned-clm-checkout
PYTHONPATH="$RELEASE_ROOT:$RELEASE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  python -m harnesses.bcp_clm prepare \
  --backend docker --tasks "$DATA_DIR/bcp/build/tasks830.jsonl" \
  --output "$DATA_DIR/bcp-clm-docker" --owner my-run-owner \
  --service-url "$BCP_SEARCH_URL" \
  --harbor-asset /path/to/harbor16-export \
  --harbor-manifest /path/to/harbor16.manifest.json
export BCP_CLM_PROFILE="$DATA_DIR/bcp-clm-docker/profile.json"
self-context run --model qwen38 --benchmark bcp --method clm --seed 0 --limit 2 --dry-run
```

Run `benchmarks/baselines/clm/bcp_search_service.py` at `BCP_SEARCH_URL` as described in
[BCP CLM](bcp-clm.md). Host-network Docker can reach loopback retrieval. The CLM
model client is host-side and needs no `BCP_MODEL_PUBLIC_URL` or E2B credentials.

Alternatively, prepare with `--backend agentenv --template VERIFIED_TEMPLATE`.
This requires E2B connection settings, `AGENTENV_OWNER`, and a sandbox-reachable
corpus-service URL rather than loopback or a wildcard. Profile and backend must
match. Tasks sent to actors contain questions only; gold answers and BCP judging
stay on the host. The extraction verifier's sentinel reward is not the BCP score.

## TB and QC with AgentENV

Set `E2B_API_URL`, `E2B_SANDBOX_URL`, private `E2B_API_KEY`, and `AGENTENV_OWNER`.
Prepare profiles and interpreters using [native launch](native-launch.md):

- Harbor 0.20.0: `TB21_PROFILE`, `QWENCLAW_PROFILE`, `NATIVE_PYTHON`.
- CLM / Harbor 0.16.1: `TB21_CLM_PROFILE`, `QWENCLAW_CLM_PROFILE`, `CLM_PYTHON`.
- OpenClaw QC actors: `QWENCLAW_PYTHON`, `QWENCLAW_OPENCLAW_HOME`,
  `QWENCLAW_PROVIDER`, plus judge settings.

Keep interpreter paths as supplied, including virtualenv `bin/python` symlinks.
ACM, SPELL, and CLM use their installed actors. Other TB methods use
`benchmarks/configs/native/mini_swe.yaml`; `NATIVE_METHOD_CONFIG` overrides it. Other QC
methods use OpenClaw. Full-round concurrency is 89 for TB and 100 for QC, with
one attempt and zero infrastructure retries.

For clients inside VMs:

```sh
export NATIVE_ADVERTISE_HOST=your-launch-host.example.org
export POLICY_PROXY_PORT=8420  # optional fixed port
```

The listener binds on `0.0.0.0` or `::`; sandbox URLs use the advertised host and
that same port. Health probes use loopback. If supplied,
`NATIVE_POLICY_PUBLIC_URL` must equal the derived listener URL. Keep the listener
reachable from sandboxes and restrict access at the network boundary.

ACM/SPELL use a raw model transport; proxy methods use the gateway, and
context-policy methods use a run-owned policy server. Native CLM's model client
runs on the host. TB/QC retain a 262,144-token model window.

Set `GATEWAY_API_KEY` to authenticate sandbox ingress. Use a different key from
`MODEL_API_KEY`: guests receive only the ingress identity (or `EMPTY` if disabled),
while provider credentials stay on the host. Public transports and policy
servers check the ingress key; health probes remain accessible. The launcher
stages a private QC config and mode-0600 runtime environment without copying
other providers or their authorization headers.

## QC judge and usage recording

Every QC run starts a judge forwarder. Set `JUDGE_BASE_URL`, `JUDGE_MODEL`, and
private `JUDGE_API_KEY` for the judge service. Host graders use loopback; native
verifiers use the address derived from `NATIVE_ADVERTISE_HOST`, also required by
QC CLM. Guests authenticate with the gateway ingress identity; the upstream
judge credential stays in the host transport process.

`judge-wire.full.jsonl` (mode 0600) records request/response bytes, retries, HTTP
errors, and interrupted responses without headers or exception messages.
`usage.json` and `run.json` separate judge, actor, and management usage, including
failed and unfinished requests. Missing usage is `null`; observed partial totals
are reported separately.

OpenClaw configs for Self-Context, SLA, and ablations enable
`compat.supportsUsageInStreaming=true` with `openai-completions` so streaming
responses include usage. Other methods retain their own streaming settings.

## Outputs

Runs write to `$OUTPUT_DIR/<model>/<benchmark>/<method>/seed-<seed>/`.
`grades.json` holds verifier scores; `run.json` holds run status and metadata;
full recording is enabled by default. Grade completion, actor exit, and recording
completion are tracked separately. A valid grade remains available after a model
budget stop or abnormal shutdown. See [results](results.md) for aggregation.
Keep runtime configs and full traces private: they can contain task content and
credentials.
