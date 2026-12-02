# BCP CLM

**English** | [简体中文](zh/bcp-clm.md)

BCP CLM defaults to **Harbor 0.16.1 with direct host Docker and host networking**. The host runs `clm_harness.clm_agent.harness:ClmAgent` through LiteLLM; bash commands and mounted skills run inside the task container. AgentENV is an optional BCP backend. The current native TB and QC integration
selects AgentENV. See [execution environments](execution-environments.md) for
the distinction between supported launch paths and host-Docker or DinD
feasibility tests.

## Dependencies

Use the Harbor 0.16.1 export and fetched CLM source in a separate Python 3.12 environment. The [native launch guide](native-launch.md) gives source-import commands. Docker mode needs the Docker CLI, Docker Compose plugin and access to the intended host daemon. The launcher/provisioner supplies these; preparation does not install software, query the daemon, build images or create containers.

```sh
python3.12 scripts/prepare_native.py \
  --harbor-version 0.16.1 \
  --harbor-source /path/to/clm-site-packages \
  --output /path/to/new/clm-native-dependencies

python3.12 -m venv /path/to/clm-venv
/path/to/clm-venv/bin/python -m pip install 'harbor==0.16.1'
/path/to/clm-venv/bin/python -m pip install /path/to/verified/clm-source
```

The job prepends the imported Harbor export to `PYTHONPATH`. For offline installation, use `--no-index --find-links` with a complete wheelhouse.

Docker mode does not need a template map or E2B credentials. The required `owner` labels the run. Host networking allows the corpus service and model endpoint to use localhost.

## Task container

Tasks use `python:3.13-slim`, one CPU and 1024 MB. The task Dockerfile is:

```dockerfile
FROM python:3.13-slim
WORKDIR /app
```

The task's `environment/docker-compose.yaml` enables host networking:

```yaml
services:
  main:
    network_mode: host
```

Keep this setting in the Compose overlay; Harbor 0.16.1's environment constructor does not accept a `network_mode` kwarg. With `docker_image="python:3.13-slim"` and `force_build=false`, Harbor uses the prebuilt image instead of rebuilding the Dockerfile. Do not rely on the Dockerfile's `WORKDIR` being applied to that image; the skill writes its answer to absolute path `/app/answer.txt`.

`python:3.13-slim` is a mutable tag. Provision the intended image on the daemon before launch and retain its resolved digest with your run inputs. Preparation does not pull or inspect images. Optional `--runtime-evidence /path/to/read-only-bcp-docker-evidence.json` records supplied image/engine metadata from a Docker report, BCP recipe or site's `bcp_clm` section. It filters unrelated fields and does not change the execution image reference.

## Prepare 830 tasks

```sh
python3.12 -m harnesses.bcp_clm prepare \
  --backend docker \
  --tasks /path/to/canonical/tasks830.jsonl \
  --output /path/to/new/bcp-clm-stage \
  --service-url http://127.0.0.1:18490 \
  --owner your-explicit-owner \
  --harbor-asset /path/to/clm-native-dependencies/harbor \
  --harbor-manifest /path/to/clm-native-dependencies/harbor.manifest.json

export BCP_NATIVE_PROFILE=/path/to/new/bcp-clm-stage/profile.json
```

Backend selection uses `--backend`, then `BCP_CLM_BACKEND`, then `docker`. The stage contains question-only actor tasks, answer-extraction verifiers, Dockerfiles, host-network Compose files, shell skills bound to the supplied corpus URL, manifests and `profile.json`.

Preparation checks the canonical830 core digest. Gold remains in the host canonical file; only questions enter actor instructions.

Offline validation and relocation do not require E2B variables in Docker mode:

```sh
python3.12 scripts/check_native.py --profile "$BCP_NATIVE_PROFILE" --check-env
python3.12 scripts/prepare_native.py --profile "$BCP_NATIVE_PROFILE" --output /path/to/new/relocated-stage
```

These commands validate local files only, not daemon health or image availability.

## Construct and run a job

```sh
mkdir -p /path/to/new
python3.12 -m harnesses.bcp_clm job \
  --profile "$BCP_NATIVE_PROFILE" --backend docker \
  --model Qwen3.6-27B --job-name q36-bcp-clm-a \
  --jobs-dir /path/to/results/native-jobs \
  --harbor-python /path/to/clm-venv/bin/python \
  --clm-source /path/to/verified/clm-source \
  --actor-base-url http://127.0.0.1:8700/v1 \
  --output /path/to/new/q36-bcp-clm-a.json \
  > /path/to/new/q36-bcp-clm-launch.json
```

This writes a new job JSON and saves the argument vector and required
child environment. Launch both together:

```sh
python3.12 - /path/to/new/q36-bcp-clm-launch.json <<'PY'
import json
import os
import subprocess
import sys

with open(sys.argv[1]) as handle:
    plan = json.load(handle)
subprocess.run(plan["argv"], env={**os.environ, **plan["environment"]}, check=True)
PY
```

Supply `OPENAI_API_KEY` and other model runtime settings normally. No key is embedded in the generated job. Use the selected venv's Python interpreter.

The generated native schema includes:

```json
{
  "n_attempts": 1,
  "datasets": [{"path": "/explicit/stage/tasks"}],
  "environment": {
    "type": "docker",
    "import_path": null,
    "kwargs": {},
    "force_build": false,
    "delete": true
  }
}
```

For a limited run, `--limit 1` sets Harbor 0.16.1's `datasets[0].n_tasks=1`; omit it for all 830 tasks. `--concurrency` controls dispatch separately. Job output paths must be new, including no existing symlink. Harbor manages each trial's own Compose project.

CLM uses 30 task steps, temperature 0, top-p 0.95, thinking off, output cap 4096, context budget 28672, reserve 2048, shrink edit gate, retry-on-limit 6, persistent nudge 0.9 and observation limit 60000. Context-edit turns are free in the task-step counter; usage includes all model calls. Each independent job has `n_attempts=1`.

## Python API

```python
from harnesses.bcp_clm import stage_tasks, build_job, convert_episodes

profile = stage_tasks(tasks830, output / "stage", backend="docker",
    service_url=corpus_url, owner=owner,
    harbor_asset=harbor16_asset, harbor_manifest=harbor16_manifest,
    runtime_evidence=optional_existing_evidence_path)

plan = build_job(profile, backend="docker", model=model,
    job_name=experiment_id, jobs_dir=output / "native-jobs",
    harbor_python=clm_python, actor_base_url=model_api_base,
    clm_source=verified_clm_source,
    # limit=1, concurrency=1,  # only when explicitly selecting a limited run
)
```

Write `plan["job"]` to a new JSON. Launch `plan["argv_prefix"] + ["--config", str(job_json)]` with `{**os.environ, **plan["environment"]}`. The profile's backend is binding: an explicit argument or `BCP_CLM_BACKEND` that disagrees with it raises a backend mismatch error.

## Optional AgentENV backend

Only an explicit selection uses AgentENV:

```sh
python3.12 -m harnesses.bcp_clm prepare \
  --backend agentenv --template YOUR_VERIFIED_BCP_TEMPLATE \
  --tasks /path/to/canonical/tasks830.jsonl --output /path/to/new/agentenv-stage \
  --service-url http://your-routable-host:18490 --owner your-explicit-owner \
  --harbor-asset /path/to/clm-native-dependencies/harbor \
  --harbor-manifest /path/to/clm-native-dependencies/harbor.manifest.json
```

AgentENV requires a BCP template and E2B connection settings at runtime. The corpus service must be reachable from the sandbox. Preparation does not build templates. Docker profiles reject template arguments/maps; AgentENV profiles require a template map. Backend selection must match the staged profile.

## Results and host-side grading

Both backends retain CLM trajectories, usage and per-turn context snapshots. The verifier only copies `/app/answer.txt` to `verifier/answer.txt`; its `reward.txt=0` remains an extraction sentinel, **not a BCP score**.

```sh
python3.12 -m harnesses.bcp_clm convert \
  --jobs /path/to/one-experiment/native-jobs \
  --tasks /path/to/canonical/tasks830.jsonl --model Qwen3.6-27B \
  --output /path/to/new/episodes.jsonl
```

Conversion checks native trajectory/usage/answer files and joins question/gold only on the host. It rejects duplicate or missing trials within an experiment. The canonical host BCP judge then scores those episodes. For a deliberately limited run, the parent API passes `expected_ids` to `convert_episodes`; the complete canonical host file still passes the same core guard.
