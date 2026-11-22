# Self-Context

Model-controlled context management for tool-using agents. Self-Context maintains
an editable working graph and lets an agent fold or restore tool observations.

## Models, benchmarks and methods

| | Supported configurations |
|---|---|
| Models | Qwen3.6-27B-FP8, Qwen3.8-27B-FP8 |
| Benchmarks | BrowseComp-Plus (830 tasks), Terminal-Bench 2.1 (89), QwenClawBench v1.1 (100) |
| Methods | Self-Context, Vanilla, SLA, CLM, SPELL, ACM-Style, Context-Folding, Self-Compacting, MEM1 |
| Ablations | Graph-only, Fold-only, Flat-XML |

Context-Folding and MEM1 use inference-time policies. CLM and SPELL have separate
runtime dependencies; see [baseline setup](docs/baselines.md).

## Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```sh
uv sync --locked --extra data --group dev
uv run --no-sync self-context --help
```

uv uses Python 3.12, downloading it if needed, and creates `.venv` locally.
`sh scripts/setup.sh` runs the same setup command. Setup installs Python packages
only, not model weights, datasets, containers or sandbox services.
Use `uv run --no-sync` before the commands below, or activate `.venv`.

For native benchmarks, `sh scripts/setup.sh --native` also creates the two
locked actor environments (Harbor 0.20.0 and CLM's Harbor 0.16.1, both with
E2B support). See [native environments](docs/native-environments.md) for the
explicit interpreter configuration.

For wheel installation, resource paths and separate native environments, see
[installation](docs/installation.md).

## Prepare models and data

Download the model checkpoints and start an SGLang service:

```sh
python scripts/download_models.py --model all --output-dir /path/to/models
bash scripts/serve_model.sh --model qwen38 --output-dir /path/to/models \
  --port 8000 --gpus 0,1,2,3
```

- [Models](docs/models.md): checkpoint downloads, local validation and serving.
- [BrowseComp-Plus](docs/browsecomp-plus.md): corpus, retrieval tokenizer and BM25 index.
- [Terminal-Bench](docs/terminal-bench.md): tasks and AgentENV templates.
- [QwenClawBench](docs/qwenclawbench.md): OpenClaw runtime, tasks and grading.

TB and QC run in AgentENV. BCP CLM runs through host Docker.

## Configure

Use `.env.example` as a reference and export your local settings:

```sh
export MODEL_DIR=/path/to/models/Qwen
export DATA_DIR=/path/to/data
export OUTPUT_DIR=/path/to/results
export MODEL_BASE_URL=http://127.0.0.1:8000/v1
export MODEL_API_KEY=EMPTY
export JUDGE_BASE_URL=http://judge-server:8000/v1
export JUDGE_MODEL=Qwen3.8-27B
```

Keep credentials in a private environment file. Wheel installations discover their
packaged resources automatically; leave `SELF_CONTEXT_ROOT` unset. Source users
can set it to the release directory when running from another working directory.

## Run

Inspect a command, then run one task:

```sh
self-context run --model qwen38 --benchmark bcp --method self-context \
  --seed 0 --limit 1 --dry-run
self-context run --model qwen38 --benchmark bcp --method self-context \
  --seed 0 --limit 1
```

Omit `--limit` to run the full benchmark. Each run writes to a new output directory.

```sh
self-context matrix --kind main > main-matrix.json
self-context matrix --kind ablation > ablation-matrix.json
python scripts/run_matrix.py --models qwen38 --benchmarks bcp \
  --methods self-context vanilla --execute
```

See [running experiments](docs/running.md), [records](docs/trajectories.md) and
[results](docs/results.md) for baseline commands, grading and aggregation.

## Use your own harness

```sh
self-context-gateway --upstream "$MODEL_BASE_URL" --model Qwen3.8-27B \
  --tokenizer "$MODEL_DIR/Qwen3.8-27B-FP8" --log-dir outputs/gateway
```

Harness and provider formats are configured independently. Both sides support
OpenAI and Anthropic. See [gateway setup](docs/gateway.md),
[protocols](docs/protocols.md) and [architecture](docs/architecture.md).

## Project layout

```text
src/self_context/   launchers, protocols and model backends
src/treeflow/       graph and context-management engine
baselines/         baseline implementations and licenses
ablations/         component ablations
harnesses/         benchmark agents and sandbox transport
configs/           model and runtime settings
scripts/           model and dataset preparation
provenance/        source references and content manifests
tests/             unit and integration tests
docs/              setup and API guides
```

See [contributing](CONTRIBUTING.md), [testing](docs/validation.md) and
[extensions](docs/extensions.md) for development.

## Licenses

First-party Self-Context code is licensed under [Apache-2.0](LICENSE).
Bundled third-party components retain their own licenses and notices, listed in
[NOTICE](NOTICE) and with their sources. In particular, CLM uses CC BY-NC 4.0.
The complete bundle, including CLM, is not unrestricted Apache-2.0 software.
