# QwenClawBench native execution

**English** | [简体中文](zh/qwenclawbench.md)

QwenClawBench uses dataset **skylenage-ai/QwenClawBench v1.1 (100 tasks)** and source `https://github.com/SKYLENAGE-AI/QwenClawBench.git` at `ca8af7f914f76082b4c27c21481da2495a5d5125`, with the packaged patch in `benchmarks/harnesses/qwenclawbench/patches/local.patch`. Supply a dataset export with a trusted SHA-256 manifest; a Hugging Face revision is not specified.

Choose the actor interface required by the policy:

- **Official OpenClaw actor:** `self-context run` starts the policy service or gateway; the QC runner handles tools, workspaces, transcripts and grading through AgentENV.
- **Harbor-installed actor:** ACM, SPELL and CLM use converted tasks and their installed-agent classes. See [native launch](native-launch.md).

Both routes need an [AgentENV profile](agentenv.md). Include converted tasks, `assets.qc_dataset` and a template map covering all 100 task IDs. The official runner requires one shared OpenClaw template containing its tools, the `node` user and grading dependencies. Supply the OpenClaw image/build and template separately. Runtime uses AgentENV.

## Convert the dataset for Harbor

The converter performs no API calls and builds no image. Resolve the installed
resource root once; the scoped `PYTHONPATH` also works with a separate native
Python interpreter:

```sh
RELEASE_ROOT="$(python -m self_context.resources)"
```

```sh
PYTHONPATH="$RELEASE_ROOT:$RELEASE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  python3.12 -m harnesses.qwenclawbench.convert \
  --dataset /path/to/vetted-qc-dataset \
  --manifest /path/to/qc-dataset.manifest.json \
  --out /path/to/new-qc-harbor-tasks \
  --image 'your-openclaw-image@sha256:YOUR_64_HEX_DIGEST'
```

Replace the image placeholder with an actual digest. Alternatively use `--prebuilt-template YOUR_VERIFIED_OPENCLAW_TEMPLATE` instead of `--image`; this retains the task image declaration and writes a sibling template map without building or pulling an image. Conversion writes instructions, workspace assets, schema-1.1 task configs and official grading files under `tests/`, separate from actor workspaces. Create a trusted manifest for the converted tasks before staging.

ACM, SPELL and CLM use `harnesses.native.launch.build_installed_job` with concurrency 100. Set `JUDGE_BASE_URL`, `JUDGE_API_KEY` and `JUDGE_MODEL`; Harbor 0.20 verifier configs store `${JUDGE_*}` references rather than secrets. The verifier converts actor logs to OpenClaw transcript format and calls official automated/judge scoring. Its code is in `benchmarks/harnesses/qwenclawbench/grader/`.

## Official actor through AgentENV

Supply a minimal OpenClaw configuration directory with the selected provider in `openclaw.json`. Do not point it at a home containing sessions, agents, workspaces or unrelated files. API keys belong in the separate runtime env file (mode 0600), not the staged assets. The runner replaces the provider base URL with the explicit policy bridge URL, sets the 131072-token context window and model ID, and adds an isolated session header.

```sh
PYTHONPATH="$RELEASE_ROOT:$RELEASE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  python3.12 -m harnesses.qwenclawbench \
  --profile /path/to/stage/profile.json \
  --model Qwen3.8-27B \
  --policy vanilla \
  --run-name q38-vanilla-qc-a \
  --provider your-provider \
  --base-url https://your-explicit-policy-bridge.example/v1 \
  --openclaw-home /path/to/minimal-openclaw-config \
  --runtime-env /path/to/private-runtime.env \
  -- \
  --model your-provider/Qwen3.8-27B \
  --judge Qwen3.8-27B \
  --concurrency 100 --runs 1 \
  --output-dir /path/to/new-results \
  --log-file /path/to/new-results/benchmark.log
```

`self-context run` constructs this argument vector, starts the packaged policy service and run-owned judge forwarder, then applies the explicit AgentENV/model/judge environment. For the direct module command, start the selected service first and supply its URL. The profile supplies the dataset; a CLI override is rejected. Docker/image/cleanup options are rejected. The wrapper forwards the judge selection to `grade_task`.

This AgentENV runner does not become a Docker runner by changing daemon
settings. Direct host Docker and DinD require separately validated environment
and workspace integration; see [execution environments](execution-environments.md).

SelfCompact and MEM1 additionally require:

```text
--policy selfcompact --exact-context-delegate --patch-receipts /path/to/new-run/patch-receipts
```

Use `mem1` for MEM1. These policies delegate raw-character overflow and CLI compaction to their exact-context bridge. They require OpenClaw compaction module SHA-256 `dcf5a830d0002b9eeb7a8b273539bf405735fab556c99a01b6b4baa0c9630c7e` and a unique selection-guard match. The runner validates each patch with `node --check` and writes receipts outside the source assets. Other builds are rejected. Their policy service limits runs to 100 model calls and a 131072-token context window. Other policies do not receive this patch.

Before launch, supply template access, Python/Node dependencies, policy bridge configuration and judge credentials. The runner transfers workspaces, collects transcripts, verifies uploaded chunks and cleans up only its own sandboxes.

## Version separation

ACM/SPELL use Harbor 0.20.0; ACM also uses mini-swe-agent 2.4.6. CLM uses Harbor 0.16.1 in a separate venv with `harnesses.native.agentenv16:ClmAgentEnv` and `clm_harness.clm_agent.harness:ClmAgent`. SPELL uses `harnesses.native.spell_agent:SpellTBAgent` for request/response and trace retention. Each installed-agent job has `n_attempts=1`. See [installation and launch](native-launch.md).
