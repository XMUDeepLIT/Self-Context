# Self-Context

[![Project Page](https://img.shields.io/badge/project-self--context.github.io-15785c)](https://self-context.github.io/) [![CI](https://github.com/XMUDeepLIT/Self-Context/actions/workflows/ci.yml/badge.svg)](https://github.com/XMUDeepLIT/Self-Context/actions/workflows/ci.yml) [![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](pyproject.toml) [![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**Let a tool-using LLM decide what to remember, what to fold, and what to restore.** Self-Context is an inference-time gateway for long-horizon agents. It adds a working graph and reversible, whole-turn context management to an existing harness, without retraining the model or replacing its task tools.

[Project page](https://self-context.github.io/) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) · [Use your own agent](#use-your-own-agent) · [Reproduce the paper](#reproduce-the-paper) · [Code map](#code-map) · [Documentation](docs/README.md)

## Quick start

On Linux/POSIX with Git, Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
git clone https://github.com/XMUDeepLIT/Self-Context.git
cd Self-Context
uv sync --locked
uv run --no-sync python quick_start.py
```

The demo needs **no API key, model, dataset, or sandbox**. Installing dependencies may need network access; the demo itself runs offline. It uses scripted model replies with the real engine so you can see the graph change, a turn fold, and the final answer. This is a mechanism demonstration, not a benchmark.

Actual output excerpt:

```text
Fold turn 1: 12384 -> 5273 serialized context characters (exact character count; not model tokens)
Answer: The River Alder runs through Larkspur, Mira Vale's birthplace.
```

## How it works

An agent's history contains useful findings alongside stale plans, repeated commands, and long tool results. Ordinary compaction can make evidence hard to recover. Self-Context gives the model two controls:

- **Working graph:** record findings, relate them to evidence, and revise them as the task progresses.
- **Whole-turn Fold/Unfold:** fold the complete interaction turn $(h_t, a_t, o_t)$—including assistant content, retained reasoning, tool calls and paired results—into one non-executable assistant summary in the critical history. Unfold restores the original turn from native history without rerunning tools.

The harness still executes the original task tools. The gateway applies the model's graph and history operations before building the next model input.

![Paper Figure 2: model, gateway, working graph, and native harness](docs/paper/method.png)

[History protocol](docs/whole-turn-fold.md) · [Architecture](docs/architecture.md) · [Why context management matters (paper Figure 1)](docs/paper/intro.png)

## Results

In the paper's three-run evaluation, Self-Context had the highest macro-average score among nine methods on both backbones and improved over Vanilla Harness on all six model–benchmark pairs. Gains are percentage points relative to Vanilla Harness.

| Backbone | Vanilla Harness | Self-Context | Gain |
|---|---:|---:|---:|
| Qwen3.6-27B | 47.8% | **51.4%** | **+3.6 pp** |
| Qwen3.8-27B | 64.1% | **69.8%** | **+5.7 pp** |

For Qwen3.8-27B, BrowseComp-Plus rose from **53.1% to 57.3%**, Terminal-Bench 2.1 from **74.2% to 82.0%**, and QwenClawBench from **65.0% to 70.2%**. Terminal-Bench and QwenClawBench also used **31.8% fewer** and **25.1% fewer** interaction turns, respectively. Turn counts do not measure tokens, latency, or inference cost. These are reported paper results, not a rerun of this release.

<details>
<summary>Paper tables and cumulative-success curves</summary>

![Paper Table 1: results for nine methods on both model backbones](docs/paper/main_results.png)

![Paper Table 2: component ablations on Qwen3.8-27B](docs/paper/ablations.png)

![Cumulative success or score by agent turn on Qwen3.8-27B](docs/paper/cumulative_success.png)

</details>

[Complete results, metrics and source data](docs/paper-results.md) · [Figure export provenance](docs/paper/README.md)

## Use your own agent

Keep your agent and tools; change the SDK base URL to the Self-Context gateway. For an OpenAI-compatible upstream, first download the matching local [actor tokenizer](docs/models.md), then start:

```sh
uv run --no-sync self-context-gateway \
  --upstream http://127.0.0.1:8000/v1 --model Qwen3.8-27B \
  --provider openai --tokenizer /path/to/Qwen3.8-27B-FP8 \
  --port 8700 --log-dir outputs/gateway-openai
```

Set your OpenAI client's base URL to `http://127.0.0.1:8700/v1`, or your Anthropic client's base URL to `http://127.0.0.1:8700`. Both harness formats can use either provider. See [Gateway](docs/gateway.md) for Anthropic upstream setup, separate provider and gateway credentials, recording, and session resume.

## Reproduce the paper

| What | Scope |
|---|---|
| Backbones | Qwen3.6-27B-FP8 (`qwen36`), Qwen3.8-27B-FP8 (`qwen38`) |
| Benchmarks | BrowseComp-Plus (`bcp`, 830 tasks), Terminal-Bench 2.1 (`tb21`, 89), QwenClawBench v1.1 (`qwenclaw`, 100) |
| Methods | Self-Context, Vanilla, SLA, CLM, SPELL, ACM-Style, Context-Folding, Self-Compacting, MEM1 |
| Ablations | Graph-only (no $\mathcal{T}$), Fold-only (no $\mathcal{G}$), Flat-XML (neither) |

Prepare the [models](docs/models.md), [data](docs/datasets.md), [baselines](docs/baselines.md), and [execution environments](docs/execution-environments.md). Terminal-Bench and QwenClawBench default to AgentENV; `NATIVE_BACKEND=docker` explicitly selects host Docker for Self-Context on those benchmarks. Use [.env.example](.env.example) as a reference, not a loaded configuration. Keep credentials private; Wheel users should leave `SELF_CONTEXT_ROOT` unset for packaged resource discovery.

```sh
uv sync --locked --extra data --group dev
uv run --no-sync self-context doctor
uv run --no-sync self-context run --model qwen38 --benchmark bcp \
  --method self-context --seed 0 --limit 1 --dry-run
```

Doctor and dry-run do not launch experiments. See the [experiment guide](docs/running.md) for single-task smoke runs, full matrices, and aggregation; see [trajectories](docs/trajectories.md) for recordings and evidence boundaries. A smoke run cannot be aggregated as a full benchmark score.

## Code map

| Where to look | What lives there |
|---|---|
| [`src/self_context/`](src/self_context/) | CLI, gateway, protocol codecs, model backends, and the [`engine/`](src/self_context/engine/) graph/history runtime |
| [`harnesses/`](harnesses/) | Benchmark harnesses and sandbox transports (`native/`, `qwenclawbench/`) |
| [`baselines/`](baselines/) | Comparison methods, shared context-policy bridges, and pinned adapters |
| [`configs/`](configs/README.md) | Model, tokenizer, environment, and provenance manifests |
| [`scripts/`](scripts/README.md) | Environment bootstrap, dataset/model staging, launch, and release tools |
| [`vendor/bcp/`](vendor/bcp/) | Vendored BrowseComp-Plus data helpers |
| [`docs/`](docs/README.md) and [`tests/`](tests/) | Topic guides, paper snapshots, and offline regression tests |

Start with [Documentation Index](docs/README.md) and [Architecture](docs/architecture.md), then see [Contributing](CONTRIBUTING.md) and [Validation](docs/validation.md) before changing the engine.

## Citation

```bibtex
@article{wang2026selfcontext,
  title   = {Self-Context: Graph-Based Context Self-Management for Long-Horizon Agents},
  author  = {Wang, Ziheng and Yang, Chengyi and Bao, Renxu and Xiang, Zhishang and Huang, Chengsong and Li, Wenhao and Zhu, Junnan and Qiu, Delai and Wang, Yining and Liu, Shengping and Su, Jinsong},
  year    = {2026},
  url     = {https://self-context.github.io/}
}
```

## License

First-party Self-Context code is [Apache-2.0](LICENSE). Bundled components retain their own licenses; for example, CLM is CC BY-NC 4.0. See [NOTICE](NOTICE) and [baseline sources](docs/baselines.md).
