# Self-Context

[![arXiv](https://img.shields.io/badge/arXiv-2612.01681-b31b1b)](https://arxiv.org/abs/2612.01681) [![HF Paper](https://img.shields.io/badge/Hugging%20Face-Paper-fcd022?logo=huggingface&logoColor=000)](https://huggingface.co/papers/2612.01681) [![Project Page](https://img.shields.io/badge/project-self--context.github.io-15785c)](https://self-context.github.io/) [![CI](https://github.com/XMUDeepLIT/Self-Context/actions/workflows/ci.yml/badge.svg)](https://github.com/XMUDeepLIT/Self-Context/actions/workflows/ci.yml) [![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](pyproject.toml) [![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**English** | [简体中文](README_zh.md)

**Let a tool-using LLM decide what to remember, what to fold, and what to restore.** Self-Context is a graph-based plug-and-play context self-management framework between a frozen LLM and its native harness, combining **history management** ($\mathcal{T}$) and **graph management** ($\mathcal{G}$) without retraining model weights or altering task tools.

[Paper](https://arxiv.org/abs/2612.01681) · [HF Paper](https://huggingface.co/papers/2612.01681) · [Project page](https://self-context.github.io/) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) · [Use your own agent](#use-your-own-agent) · [Reproduce the paper](#reproduce-the-paper) · [Code map](#code-map) · [Attribution](#acknowledgments--third-party-attribution) · [Documentation](docs/README.md)

[![Self-Context Keynote Overview: Dilemma, Mechanism & Results](https://self-context.github.io/static/media/showcase_en.gif)](https://self-context.github.io/static/media/showcase_en.mp4)

## Quick start

On Linux/POSIX with Git, Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
git clone https://github.com/XMUDeepLIT/Self-Context.git
cd Self-Context
uv sync --locked
uv run --no-sync python quick_start.py
```

The demo runs offline with **no API key, model weights, dataset, or sandbox**, driving the real graph and whole-turn fold engine with scripted replies.

Actual output excerpt:

```text
Fold turn 1: 12384 -> 5273 serialized context characters (exact character count; not model tokens)
Answer: The River Alder runs through Larkspur, Mira Vale's birthplace.
```

## How it works

Long-horizon agents face two core context bottlenecks: **accumulating context noise** under direct accumulation (`Vanilla Harness`) and **irreversible context compaction** when external summarizers overwrite raw clues that later turns need again. Self-Context exposes context curation to the actor itself, assembling the next model-facing context $c_t = F_t \oplus G_t$ at each turn:

```text
  Agent Harness (OpenAI / Anthropic SDK, unchanged tools & verifiers)
        │  native history H_t
        ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  Self-Context Gateway  (c_t = F_t ⊕ G_t)                        │
  │   • Graph Management 𝒢   : <node op="add|edit|link|remove" .../>│
  │   • History Management 𝒯 : <node op="fold|unfold" turns="k"/>   │
  └─────────────────────────────────────────────────────────────────┘
        │  next context c_t                  ▲  <graph> ops + action
        ▼                                    │
  Upstream LLM (vLLM / SGLang / OpenAI / Anthropic)
```

- **Editable working graph** ($`G_t = \mathcal{G}(G_{t-1}, u_t^{\mathcal{G}})`$): maintains `goal`, `subgoal`, `finding`, `hypothesis`, `plan`, and `answer` nodes via `add`, `edit`, `link`, and `remove` (`0.88×` remove-to-add ratio across 255,208 recorded operations).
- **Critical history** ($`F_t = \mathcal{T}(H_t, U_t)`$): folds a complete interaction turn $(h_i, a_i, o_i)$—assistant content, retained reasoning, tool calls, and paired tool results—into a concise assistant summary note while preserving native history $H_t$ so `unfold` can restore any raw turn losslessly on demand.

The harness executes native task tools unchanged; the gateway strips `<graph>` blocks from outbound responses and updates $F_t$ and $G_t$ before constructing the next input.

![Paper Figure 2: model, gateway, working graph, and native harness](docs/paper/method.png)

[History protocol](docs/whole-turn-fold.md) · [Architecture](docs/architecture.md) · [Why context self-management matters (paper Figure 1)](docs/paper/intro.png)

## Results

Across three independent runs on **BrowseComp-Plus** (search), **Terminal-Bench 2.1** (code), and **QwenClawBench v1.1** (working), Self-Context achieves the highest macro-average score among all nine evaluated methods on both backbones and improves over Vanilla Harness on all six model–benchmark pairs. Gains are percentage points relative to Vanilla Harness.

| Backbone | Vanilla Harness | Self-Context | Gain |
|---|---:|---:|---:|
| Qwen3.6-27B | 47.8% | **51.4%** | **+3.6 pp** |
| Qwen3.8-27B | 64.1% | **69.8%** | **+5.7 pp** |

On Qwen3.8-27B, BrowseComp-Plus improves from **53.1% to 57.3%**, Terminal-Bench 2.1 from **74.2% to 82.0%**, and QwenClawBench v1.1 from **65.0% to 70.2%**, while Terminal-Bench 2.1 and QwenClawBench v1.1 use **31.8% fewer** and **25.1% fewer** interaction turns, respectively.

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

Set your OpenAI client's base URL to `http://127.0.0.1:8700/v1`, or your Anthropic client's base URL to `http://127.0.0.1:8700`. Both harness formats can use either provider. You can also embed the working graph or ASGI gateway directly in Python:

```python
from self_context import GatewayConfig, Graph, create_app, serialize_graph

# 1. Inspect or drive the working graph directly
graph = Graph()
graph.add("g", "Find Mira Vale's birthplace river", turn=0, type="goal")
graph.add("f1", "Born in Larkspur (River Alder)", turn=1, type="finding", parents=["g"])
print(serialize_graph(graph))

# 2. Or mount the ASGI gateway in-process with explicit settings
app = create_app(
    GatewayConfig(
        provider="openai",
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen3.8-27B",
        default_mode="self_context",
    )
)
```

See [Gateway](docs/gateway.md) for Anthropic upstream setup, separate provider and gateway credentials, recording, and session resume.

## Reproduce the paper

| What | Scope |
|---|---|
| Backbones | Qwen3.6-27B-FP8 (`qwen36`), Qwen3.8-27B-FP8 (`qwen38`) |
| Benchmarks | BrowseComp-Plus (`bcp`, 830 search tasks), Terminal-Bench 2.1 (`tb21`, 89 code tasks), QwenClawBench v1.1 (`qwenclaw`, 100 working tasks) |
| Methods | Self-Context, Vanilla Harness, Mem1, Spell, SLA, Self-Compact, Context-Folding, CLM, ACM |
| Ablations | `w/o` $\mathcal{T}$ (`graph-only`), `w/o` $\mathcal{G}$ (`fold-only`), `w/o` $\mathcal{T}$ `and` $\mathcal{G}$ (`flat-xml`) |

Prepare the [models](docs/models.md), [data](docs/datasets.md), [baselines](docs/baselines.md), and [execution environments](docs/execution-environments.md). Terminal-Bench 2.1 and QwenClawBench v1.1 default to AgentENV; `NATIVE_BACKEND=docker` selects host Docker for Self-Context on those benchmarks. Keep credentials private (see [.env.example](.env.example)), and leave `SELF_CONTEXT_ROOT` unset when running from an installed wheel.

```sh
uv sync --locked --extra data --group dev
uv run --no-sync self-context doctor
uv run --no-sync self-context run --model qwen38 --benchmark bcp \
  --method self-context --seed 0 --limit 1 --dry-run
```

See the [experiment guide](docs/running.md) for single-task smoke checks, full 3-seed matrices, and score aggregation, and [trajectories](docs/trajectories.md) for wire recording and trace verification.

## Code map

| Where to look | What lives there |
|---|---|
| [`src/self_context/`](src/self_context/) | CLI, gateway, protocol codecs, model backends, and the [`engine/`](src/self_context/engine/) graph/history runtime |
| [`benchmarks/`](benchmarks/README.md) | Benchmark [`harnesses/`](benchmarks/harnesses/), comparison [`baselines/`](benchmarks/baselines/), [`configs/`](benchmarks/configs/README.md), and [`vendor/bcp/`](benchmarks/vendor/bcp/) helpers |
| [`scripts/`](scripts/README.md) | Environment bootstrap, dataset/model staging, launch, and release tools |
| [`docs/`](docs/README.md) | Architecture, protocol, reproduction guides, and paper result snapshots |
| [`tests/`](tests/) | Offline unit, gateway, protocol, and release-hygiene regression tests |

Start with [Documentation Index](docs/README.md) and [Architecture](docs/architecture.md), then see [Contributing](CONTRIBUTING.md) and [Validation](docs/validation.md) before changing the engine.

## Acknowledgments & Third-Party Attribution

Our evaluation infrastructure and comparison baselines build upon open-source benchmarks, agent harnesses, and context-management implementations. All adapted or bundled third-party components retain their upstream copyright notices, pinned revisions, and licenses:

| Category | Project / Paper | Upstream Repository & Pinned Revision | License | Local Path |
|---|---|---|---|---|
| **Agent Harness** | Harbor | [laude-institute/harbor](https://github.com/laude-institute/harbor) (`v0.20.0`, `v0.16.1`) | Apache-2.0 | [`benchmarks/harnesses/native/`](benchmarks/harnesses/native/) |
| **Agent Harness** | mini-SWE-agent | [SWE-agent/mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) (`v2.4.6`) | MIT | [`benchmarks/harnesses/native/`](benchmarks/harnesses/native/) |
| **Benchmark** | BrowseComp-Plus | [texttron/BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus) (Chen et al., 2025) | MIT (dataset card) | [`benchmarks/vendor/bcp/`](benchmarks/vendor/bcp/) |
| **Benchmark** | Terminal-Bench 2.1 | [laude-institute/terminal-bench](https://github.com/laude-institute/terminal-bench) (`2.1`) | Apache-2.0 | [`benchmarks/harnesses/native/`](benchmarks/harnesses/native/) |
| **Benchmark** | QwenClawBench v1.1 | [SKYLENAGE-AI/QwenClawBench](https://github.com/SKYLENAGE-AI/QwenClawBench) (`ca8af7f9`) | MIT | [`benchmarks/harnesses/qwenclawbench/`](benchmarks/harnesses/qwenclawbench/) |
| **Baseline** | SLA | [Alex-q-z/stateless-language-agents](https://github.com/Alex-q-z/stateless-language-agents) (`1271183f`) | Paper reference | [`benchmarks/baselines/sla/`](benchmarks/baselines/sla/) |
| **Baseline** | CLM | [facebookresearch/context-language-models](https://github.com/facebookresearch/context-language-models) (`648a48b2`) | CC BY-NC 4.0 | [`benchmarks/baselines/clm/`](benchmarks/baselines/clm/) |
| **Baseline** | Spell | [lukejoconnor/spell](https://github.com/lukejoconnor/spell) (`29cc9201`) | MIT | [`benchmarks/baselines/spell/`](benchmarks/baselines/spell/) |
| **Baseline** | ACM | [lixiaochuan2020/agentic-context-management](https://github.com/lixiaochuan2020/agentic-context-management) (`f06f90e7`) | MIT | [`benchmarks/baselines/acm/`](benchmarks/baselines/acm/) |
| **Baseline** | Context-Folding | [sunnweiwei/FoldAgent](https://github.com/sunnweiwei/FoldAgent) (`58a2d696`) | Apache-2.0 | [`benchmarks/baselines/folding/`](benchmarks/baselines/folding/) |
| **Baseline** | Self-Compact | [tianjianl/selfcompact](https://github.com/tianjianl/selfcompact) (`12958172`) | MIT | [`benchmarks/baselines/selfcompact/`](benchmarks/baselines/selfcompact/) |
| **Baseline** | Mem1 | [MIT-MI/MEM1](https://github.com/MIT-MI/MEM1) (`7571dcca`) | MIT | [`benchmarks/baselines/mem1/`](benchmarks/baselines/mem1/) |
| **Style Config** | Google Python Style | [google/styleguide](https://github.com/google/styleguide) (`pylintrc`) | Apache-2.0 | [`.pylintrc`](.pylintrc) |

Full file-level SHA-256 provenance manifests and license texts are provided in [`NOTICE`](NOTICE), [`benchmarks/harnesses/NOTICE.md`](benchmarks/harnesses/NOTICE.md), [`benchmarks/vendor/bcp/NOTICE.md`](benchmarks/vendor/bcp/NOTICE.md), and [`benchmarks/configs/provenance/`](benchmarks/configs/provenance/).

## Citation

```bibtex
@misc{wang2026self-context,
  title         = {Self-Context: Graph-Based Context Self-Management for Long-Horizon Agents},
  author        = {Ziheng Wang and Chengyi Yang and Renxu Bao and Zhishang Xiang and Chengsong Huang and Wenhao Li and Junnan Zhu and Delai Qiu and Yining Wang and Shengping Liu and Jinsong Su},
  year          = {2026},
  eprint        = {2612.01681},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.01681}
}
```

## License

First-party Self-Context code is [Apache-2.0](LICENSE). Bundled components retain their own licenses; for example, CLM is CC BY-NC 4.0. See [NOTICE](NOTICE) and [baseline sources](docs/baselines.md).
