# AgentENV setup

The repository's current Terminal-Bench and QwenClawBench integration uses
prebuilt AgentENV sandboxes through the E2B SDK. An installed `aenv` CLI alone
does not establish runtime access or template readiness. See
[execution environments](execution-environments.md) for AgentENV, DinD and
host-Docker feasibility and their distinct validation requirements. Use Python 3.12 and separate environments for Harbor **0.20.0** (ACM/SPELL) and **0.16.1** (CLM). ACM also needs mini-swe-agent **2.4.6** and an offline runtime bundle. See [native launch](native-launch.md) for dependency import, installation and job commands.

## Required assets

Supply these assets before preparing a profile:

- Task exports and their trusted SHA-256 manifests.
- Harbor source/package export with the required file layout and version listed in `benchmarks/configs/provenance/native_sources.json`.
- For ACM, mini-swe-agent source and the offline bundle containing CPython, uv, wheels, requirements and the musl repair.
- A task-ID-to-template map covering every task. TB can use a different template per task; the official QC runner requires one shared OpenClaw template.
- For QC, the dataset export as well as the converted Harbor tasks. The template must include OpenClaw, its tools, the `node` user and grading dependencies.

Task exports, runtime binaries and templates are supplied separately. Preparation checks local content; remote template availability and contents must be checked with the template maintainer. The transport uses prebuilt templates and does not build images. Service-wide CPU, memory and sandbox admission limits belong to the caller or
AgentENV service. Configured per-job concurrency is 89 for TB and 100 for QC;
these are trial limits, not evidence that a host can admit that many sandboxes.

Each asset directory has a manifest stored **outside** that directory:

```json
{
  "schema": 1,
  "source": "owner-maintained artifact identifier",
  "license": "component license and notices identifier",
  "files": {"relative/path": "64-character SHA-256"}
}
```

Use `harnesses.native.assets.digest_tree(Path(...))` for dependency directories and `digest_tree(Path(...), task_assets=True)` for tasks/datasets. The latter retains project fixtures named `tests` or `logs`. Obtain trusted manifests from the asset maintainer; investigate hash mismatches before replacing them. Keep credentials, `.env`, jobs and workspaces out of dependency exports.

## Profile

Paths are relative to the profile, or absolute:

```json
{
  "schema": 1,
  "benchmark": "terminal-bench",
  "harbor_version": "0.20.0",
  "tasks": "assets/tb-tasks",
  "task_manifest": "manifests/tb.json",
  "template_map": "templates.json",
  "owner": "your-explicit-owner",
  "assets": {
    "harbor": {"path": "assets/harbor", "manifest": "manifests/harbor.json"},
    "mini_swe": {"path": "assets/mini-swe-agent", "manifest": "manifests/mini.json"},
    "offline_bundle": {"path": "assets/offline-bundle", "manifest": "manifests/runtime.json"}
  }
}
```

For CLM, use `harbor_version: "0.16.1"` and its Harbor export; omit the mini-swe and offline-bundle assets. For QC, set `benchmark` to `qwenclawbench` and add `assets.qc_dataset` with `path` and `manifest`. That directory contains dataset `tasks/` and `assets/`; the top-level `tasks` path points to the converted Harbor tasks.

`templates.json` is a JSON object mapping each task directory ID to a prebuilt template ID. Its keys must exactly match the task set.

## Prepare and check

Load connection credentials from a secret manager or private shell:

```sh
export E2B_API_URL='https://your-agentenv-api.example'
export E2B_SANDBOX_URL='https://your-agentenv-sandbox.example'
export E2B_API_KEY='your-runtime-secret'
export AGENTENV_OWNER='your-explicit-owner'
python3.12 scripts/check_native.py --profile /path/to/profile.json --check-env
python3.12 scripts/prepare_native.py --profile /path/to/profile.json --output /path/to/new-stage
python3.12 scripts/check_native.py --profile /path/to/new-stage/profile.json --check-env
```

`AGENTENV_OWNER` must match the profile owner. Preparation validates and copies local assets into a new directory; it makes no service calls. Existing directories are not overwritten. Remove partial output from a failed preparation before retrying. Profiles contain paths and ownership, not connection secrets.

## Runtime behavior

- `harnesses.native.agentenv:AgentEnvEnvironment` serves Harbor 0.20.0; `harnesses.native.agentenv16:ClmAgentEnv` serves CLM on 0.16.1.
- `AGENTENV_PATH_MAP` optionally supplies a JSON task-ID-to-PATH mapping. Template proxy/mirror settings are cleaned before execution; [guest egress](terminal-bench.md#optional-guest-egress) can be configured separately.
- Actor setup uploads task environments or QC workspaces. Pre-baked `/tests` is removed before the actor starts; verifier files are uploaded only for grading. QC workspaces are owned by `node:node`.
- File uploads verify chunk sizes and the assembled SHA-256. Directory uploads use checked archives. Failed uploads stop the trial.
- `harnesses.native.offline_agent:MiniSweAgentOffline` installs the offline controller. `harnesses.native.policy_agent:MiniSweAgentOurs` adds the selected policy payload and rule-pool transfer/merge. Direct callers must set `NATIVE_POLICY_PAYLOAD` before actor import; the main launcher stages ACM automatically.

## Licenses

Preserve `benchmarks/harnesses/NOTICE.md` and the Harbor Apache-2.0, mini-swe-agent MIT and QwenClawBench MIT notices in `benchmarks/harnesses/licenses/`. External tasks, wheels, OpenClaw assets and policy packages have their own access and redistribution terms.
