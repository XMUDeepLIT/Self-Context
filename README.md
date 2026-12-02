# Self-Context

[![arXiv](https://img.shields.io/badge/arXiv-2612.01681-b31b1b)](https://arxiv.org/abs/2612.01681) [![Project Page](https://img.shields.io/badge/project-self--context.github.io-15785c)](https://self-context.github.io/) [![CI](https://github.com/XMUDeepLIT/Self-Context/actions/workflows/ci.yml/badge.svg)](https://github.com/XMUDeepLIT/Self-Context/actions/workflows/ci.yml) [![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](pyproject.toml) [![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**Let a tool-using LLM decide what to remember, what to fold, and what to restore.** Self-Context is an inference-time gateway for long-horizon agents. It adds a working graph and reversible, whole-turn context management to an existing harness, without retraining the model or replacing its task tools.

[Paper](https://arxiv.org/abs/2612.01681) · [Project page](https://self-context.github.io/) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) · [Use your own agent](#use-your-own-agent) · [Reproduce the paper](#reproduce-the-paper) · [Code map](#code-map) · [Attribution](#acknowledgments--third-party-attribution) · [Documentation](docs/README.md)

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

Conventional long-horizon harnesses either accumulate raw interaction logs until attention degrades (`Vanilla`), or trigger external summarization / sliding-window rules that overwrite evidence irreversibly. Self-Context instead exposes context curation as an **intrinsic, reversible control surface** for the frozen LLM itself—synthesizing an effective prompt $c_t = \mathcal{F}_t \oplus \mathcal{G}_t$ at every turn without changing model weights or benchmark verifiers:

```text
  Agent Harness (OpenAI / Anthropic SDK, unchanged tools & verifiers)
        │  raw trajectory H_t
        ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  Self-Context Gateway  (c_t = F_t ⊕ G_t)                        │
  │   • Working Graph G_t : <node op="add|edit|remove" .../>        │
  │   • Whole-Turn Fold   : <node op="fold|unfold" turns="k"/>      │
  └─────────────────────────────────────────────────────────────────┘
        │  curated prompt c_t                ▲  <graph> ops + action
        ▼                                    │
  Upstream LLM (vLLM / SGLang / OpenAI / Anthropic)
```

- **Working graph ($\mathcal{G}_t$):** record verified findings, relate hypotheses to evidence, and prune obsolete plans as the task progresses (`0.88×` prune-to-add ratio across 255k operations).
- **Whole-turn Fold/Unfold ($\mathcal{F}_t$):** fold a complete interaction unit $(h_i, a_i, o_i)$—including assistant content, retained reasoning, tool calls, and paired tool results—into one non-executable assistant summary note. `unfold` restores the exact raw turn from native history on demand without re-executing tools.

The harness still executes the original task tools; the gateway strips `<graph>` blocks from the outbound reply and applies graph and fold updates before assembling $c_{t+1}$.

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

Set your OpenAI client's base URL to `http://127.0.0.1:8700/v1`, or your Anthropic client's base URL to `http://127.0.0.1:8700`. Both harness formats can use either provider. You can also embed the working graph or ASGI gateway directly in Python:

```python
from self_context import GatewayConfig, Graph, create_app, serialize_graph

# 1. Inspect or drive the working graph directly
graph = Graph()
graph.add("g", "Find Mira Vale's birthplace river", turn=0, type="goal")
graph.add("f1", "Born in Larkspur (River Alder)", turn=1, type="fact", parents=["g"])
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
| **Baseline** | SPELL | [lukejoconnor/spell](https://github.com/lukejoconnor/spell) (`29cc9201`) | MIT | [`benchmarks/baselines/spell/`](benchmarks/baselines/spell/) |
| **Baseline** | ACM-Style | [lixiaochuan2020/agentic-context-management](https://github.com/lixiaochuan2020/agentic-context-management) (`f06f90e7`) | MIT | [`benchmarks/baselines/acm/`](benchmarks/baselines/acm/) |
| **Baseline** | Context-Folding | [sunnweiwei/FoldAgent](https://github.com/sunnweiwei/FoldAgent) (`58a2d696`) | Apache-2.0 | [`benchmarks/baselines/folding/`](benchmarks/baselines/folding/) |
| **Baseline** | Self-Compacting | [tianjianl/selfcompact](https://github.com/tianjianl/selfcompact) (`12958172`) | MIT | [`benchmarks/baselines/selfcompact/`](benchmarks/baselines/selfcompact/) |
| **Baseline** | MEM1 | [MIT-MI/MEM1](https://github.com/MIT-MI/MEM1) (`7571dcca`) | MIT | [`benchmarks/baselines/mem1/`](benchmarks/baselines/mem1/) |
| **Style Config** | Google Python Style | [google/styleguide](https://github.com/google/styleguide) (`pylintrc`) | Apache-2.0 | [`.pylintrc`](.pylintrc) |

Full file-level SHA-256 provenance manifests and license texts are provided in [`NOTICE`](NOTICE), [`benchmarks/harnesses/NOTICE.md`](benchmarks/harnesses/NOTICE.md), [`benchmarks/vendor/bcp/NOTICE.md`](benchmarks/vendor/bcp/NOTICE.md), and [`benchmarks/configs/provenance/`](benchmarks/configs/provenance/).

## Citation

```bibtex
@misc{wang2026selfcontextgraphbasedcontextselfmanagement,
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
