# Native installed-agent launch

**English** | [简体中文](zh/native-launch.md)

ACM, SPELL and CLM run as Harbor-installed agents on Terminal-Bench (89 tasks) and QwenClawBench (100 tasks). Supply a model endpoint, task profile and AgentENV connection settings. Each job uses `n_attempts=1`; create separate configs for independent runs. Global resource admission is managed by the AgentENV service.

## 1. Import dependencies

Dependency import and profile preparation only read and copy local files. Installation uses pip; executing the generated Harbor command starts trials. Run these commands from the release root with Python 3.12.

For a supplied native-source tree matching the layout below:

```sh
python3.12 scripts/prepare_native.py \
  --source-root /path/to/native-sources \
  --output /path/to/new/native-dependencies
```

This imports:

- `tb21/harbor`: Harbor 0.20.0 source.
- `tb21/harbor_ext/agents/mini-swe-agent-local/mini-swe-agent`: mini-swe-agent 2.4.6.
- `swepro/agent-mini-swe-local-musl`: offline installer, wheels, CPython, uv and musl shim.

Or supply the paths individually:

```sh
python3.12 scripts/prepare_native.py \
  --harbor-source /supplied/harbor-source \
  --mini-swe-source /supplied/mini-swe-agent-source \
  --offline-bundle /supplied/offline-runtime-bundle \
  --output /path/to/new/native-dependencies
```

The output contains source/runtime assets, per-component manifests and `dependencies.json`. Import checks the required file layout and dependency versions, then writes manifests for the supplied content. Supply the binary offline bundle separately.

### CLM dependencies

CLM uses Harbor 0.16.1 in a separate environment. Supply an installed distribution root containing `harbor/` and `harbor-0.16.1.dist-info/`:

```sh
python3.12 scripts/prepare_native.py \
  --harbor-version 0.16.1 \
  --harbor-source /path/to/clm-site-packages \
  --output /path/to/new/clm-native-dependencies
```

The export must include the required package files, metadata and licenses, and declare Harbor 0.16.1. Its manifest checks the integrity of the staged content. Job construction prepends it to `PYTHONPATH`.

### Install

From the release root, create the development environment and both isolated
actor environments in one command:

```sh
./scripts/setup.sh --native
export NATIVE_PYTHON="$PWD/benchmarks/configs/environments/native/.venv/bin/python"
export CLM_PYTHON="$PWD/benchmarks/configs/environments/clm/.venv/bin/python"
```

The two actor projects have separate `uv.lock` files. They install Harbor with
its E2B extra, at 0.20.0 and 0.16.1 respectively; they do not start a sandbox or
fetch model weights. To install just one actor environment, use
`./scripts/setup_native.sh --only native` or `--only clm`.
See [native environment setup](native-environments.md) for dependency details.

Fetch CLM using the [baseline installation command](baselines.md#clm-installation-and-retrieval-skills)
and pass the verified `clm_source` directory to the job constructor. Keep
interpreter installation separate from source and task-asset staging.

## 2. Stage a profile

See the [AgentENV profile example](agentenv.md#profile). Profiles contain `benchmark`, `tasks`, `task_manifest`, `template_map`, `owner`, `harbor_version` and `assets`. Asset entries use `{ "path": ..., "manifest": ... }`, as emitted in `dependencies.json`. Paths can be absolute or relative to the profile.

Use Harbor 0.20.0 for ACM/SPELL and 0.16.1 for CLM. CLM only needs its Harbor asset; ACM also needs mini-swe and the offline bundle. Create task manifests with `digest_tree(path, task_assets=True)` to retain project test/log fixtures; use `digest_tree(path)` for dependencies.

QC needs `assets.qc_dataset` alongside the converted Harbor tasks. Convert the dataset with:

```sh
python3.12 -m harnesses.qwenclawbench.convert \
  --dataset /supplied/qc-v1.1 \
  --manifest /supplied/qc.manifest.json \
  --out /path/to/new/qc-harbor-tasks \
  --image 'your-attested-openclaw-image@sha256:YOUR_VERIFIED_64_HEX_DIGEST'
```

Replace the image placeholder with an actual digest. Alternatively use `--prebuilt-template YOUR_KNOWN_OPENCLAW_TEMPLATE` instead of `--image`. This writes a sibling `<out>.templates.json` map and retains the task Dockerfile's `qwenclaw/openclaw:2026.7.35` declaration. Runtime uses the supplied template without pulling or building that image.

Keep verifier scripts and grading data under `tests/`, separate from actor workspaces. Profile checks compare workspace contents with the dataset specification, including legitimate project test/log fixtures. Grading files are uploaded only after actor execution.

Supply a trusted converted-task manifest and a complete task-ID-to-template map, then check and stage:

```sh
python3.12 scripts/check_native.py --profile /supplied/native-profile.json
python3.12 scripts/prepare_native.py --profile /supplied/native-profile.json --output /path/to/new/stage
```

Staging requires `E2B_API_URL`, `E2B_SANDBOX_URL`, `E2B_API_KEY` and `AGENTENV_OWNER`, matching the profile owner. It copies local inputs; check remote template availability separately.

## 3. Construct and execute a job

```python
from harnesses.native.launch import build_installed_job

plan = build_installed_job(
    profile_path,
    policy="acm",                     # acm | spell | clm
    model="Qwen3.8-27B",              # or Qwen3.6-27B
    job_name=experiment_id,
    jobs_dir=output / "native-jobs",
    harbor_python=native_venv / "bin/python",
    actor_base_url=model_api_base,
    method_config=acm_yaml,            # ACM only
    policy_payload=acm_payload_dir,    # ACM only
    # spell_bundle=..., shim=...,      # SPELL only
    # clm_source=verified_clm_source,   # CLM if not installed
)
```

The return value includes `job`, `environment`, `argv_prefix` and `artifact_contract`. Write `job` to a new JSON config, then use both the returned command and environment:

```python
argv = [*plan["argv_prefix"], "--config", str(new_job_json)]
env = {**os.environ, **plan["environment"]}
subprocess.run(argv, env=env, check=True)
```

Load runtime keys before execution: ACM uses `MSWEA_API_KEY`; SPELL/CLM use `OPENAI_API_KEY`. Keep keys and AgentENV credentials out of generated configs. QC grading also requires `JUDGE_BASE_URL`, `JUDGE_API_KEY` and `JUDGE_MODEL`; configs use `${JUDGE_*}` references resolved during verification.

CLI equivalent for ACM:

```sh
python3.12 -m harnesses.native.launch \
  --profile /path/to/stage/profile.json --policy acm \
  --method-config /path/to/acm.yaml \
  --policy-payload /path/to/acm/payload \
  --model Qwen3.8-27B --actor-base-url https://your-model-backend.example/v1 \
  --job-name q38-qc-acm-a --jobs-dir /path/to/results/native-jobs \
  --harbor-python /path/to/native-venv/bin/python \
  --output /path/to/new/q38-qc-acm-a.json
```

This writes the config and prints a launch plan; it does not execute Harbor. The command is `<harbor-python> -m harbor.cli.main run --config <new-job.json>` with the plan's environment.

For SPELL, replace the ACM arguments with `--policy spell --spell-bundle /supplied/spell-bundle.tar --shim /supplied/musl_shim`. Its installed actor is `harnesses.native.spell_agent:SpellTBAgent`, which retains request/response and trace artifacts. For CLM, use `--policy clm --clm-source /path/to/verified/clm-source` and the CLM profile/venv. CLM's actor is `clm_harness.clm_agent.harness:ClmAgent`; its TB/QC transport is `harnesses.native.agentenv16:ClmAgentEnv`.

The bundled ACM YAML defaults to `step_limit=100`, temperature 0.6, top-p 0.95, output cap 32768 and thinking enabled. A supplied ACM YAML controls those settings. SPELL uses `depth=100`; CLM uses `max_steps=100`, a 32000-token context budget and free context-edit turns. Their constructor settings use the same sampling defaults.

## 4. Collect results

Harbor downloads `/logs/agent` to `<trial>/agent`. Jobs leave `include_logs` and `exclude_logs` empty to collect the whole directory. `harnesses.native.results.extract_native_results(jobs, benchmark, policy, expected_ids=...)` requires:

- ACM: `agent/mini-swe-agent.trajectory.json`, `agent/trajectory.json`.
- SPELL: request/response JSON, `agent/spell-trace/trace.edn` and generated `agent/spell-trace/*.spl` programs (`trace=true`).
- CLM: `agent/trajectory.json`, `agent/usage.json`, `agent/context_snapshots/turn-*.json`.
- Every trial: `result.json` and verifier reward; QC also needs `verifier/grading.json` and `verifier/transcript.json`.

Extraction checks reward ranges and QC grading/reward agreement. It keeps valid grades when an actor raises, records actor exceptions separately, and leaves missing grades as gaps. Duplicate attempts and missing required trajectories are rejected.

```sh
python3.12 scripts/check_native.py --profile /path/to/stage/profile.json \
  --jobs /path/to/one-experiment/native-jobs --policy acm \
  --output /path/to/new/native-results.jsonl
```

## Environment boundaries

The native TB/QC integration above selects AgentENV. Direct host Docker and
DinD can be tested independently, but daemon access alone does not validate a
benchmark task profile, workspace installation or verifier. A host-socket mount
uses the host daemon and is not DinD. See
[execution environments](execution-environments.md) for the three routes and
the evidence required before calling a deployment ready.

## BCP CLM: host Docker

BCP CLM uses Harbor 0.16.1 with direct host Docker and host networking. See [BCP CLM](bcp-clm.md) for job execution, image settings, optional AgentENV configuration and host-side grading.

```sh
python3.12 -m harnesses.bcp_clm prepare \
  --backend docker \
  --tasks /path/to/canonical/tasks830.jsonl \
  --output /path/to/new/bcp-clm-stage \
  --service-url http://127.0.0.1:18490 --owner your-explicit-owner \
  --harbor-asset /path/to/clm-native-dependencies/harbor \
  --harbor-manifest /path/to/clm-native-dependencies/harbor.manifest.json
export BCP_NATIVE_PROFILE=/path/to/new/bcp-clm-stage/profile.json
```

The Python API provides `stage_tasks(...)`, `build_job(...)` and `convert_episodes(...)`. Staging uses `backend=`, then `BCP_CLM_BACKEND`, then `docker`. Job construction must use the backend in the profile. AgentENV requires `--backend agentenv --template YOUR_VERIFIED_BCP_TEMPLATE` and connection settings.
