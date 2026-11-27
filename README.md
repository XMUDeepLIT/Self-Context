# Self-Context

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](pyproject.toml)
[![uv locked](https://img.shields.io/badge/uv-locked-555)](uv.lock)
[![CI](https://github.com/XMUDeepLIT/Self-Context/actions/workflows/ci.yml/badge.svg)](https://github.com/XMUDeepLIT/Self-Context/actions/workflows/ci.yml)

**Model-controlled context self-management for long-horizon agents.**

[Paper results](#main-results) · [Framework](#framework) ·
[Quick start](#quick-start) · [Use your own agent](#use-your-own-agent) ·
[Reproduction](#reproduce-experiments) · [Installation](docs/installation.md) ·
[Documentation](docs/architecture.md) · [Contributing](CONTRIBUTING.md)

Self-Context sits between an LLM and its native harness. The model maintains
an editable working graph and decides which complete interaction turns to
fold or restore. Task tools and model parameters stay unchanged.

## Why Self-Context?

Long interaction histories accumulate noise. Compaction can also separate
findings from the directions explored and the evidence behind a decision.
Self-Context addresses both problems with structured findings and recoverable
interaction history.

![Paper Figure 1: context noise and exploration coherence](assets/paper/intro.png)

- **Structured exploration:** record findings, hypotheses and failed attempts;
  link evidence across branches and revise conclusions as the task progresses.
- **Recoverable history:** folding replaces a selected turn's
  assistant content, retained reasoning, tool calls and paired results with one summary message. `unfold`
  restores the original turn without executing its tools again.
- **Native harness integration:** retain the agent's task tools and connect
  through OpenAI or Anthropic message interfaces, without retraining the model.

## Main results

**Highest macro-average score among the nine evaluated methods with both
backbones.** Across BrowseComp-Plus, Terminal-Bench 2.1 and QwenClawBench,
Self-Context improves over Vanilla Harness on all six model/benchmark pairs.

| Backbone | Vanilla Harness macro score | Self-Context macro score | Gain |
|---|---:|---:|---:|
| Qwen3.6-27B | 47.8% | **51.4%** | **+3.6 pp** |
| Qwen3.8-27B | 64.1% | **69.8%** | **+5.7 pp** |

With **Qwen3.8-27B**, the benchmark score improvements are:

- **+4.2 percentage points** on BrowseComp-Plus: 53.1% to **57.3%**.
- **+7.8 percentage points** on Terminal-Bench 2.1: 74.2% to **82.0%**.
- **+5.2 percentage points** on QwenClawBench: 65.0% to **70.2%**.

Higher scores come with fewer interaction turns on the code and working
benchmarks. With Qwen3.8-27B, Terminal-Bench falls from **49.3 to 33.6 turns
(31.8% fewer)** and QwenClawBench from **17.1 to 12.8 (25.1% fewer)**.
These are interaction turns, not token counts, latency or total inference cost.

![Paper Table 1: all nine methods with both model backbones](assets/paper/main_results.png)

Scores above are the paper's reported means over three runs. Gains are
**percentage points relative to Vanilla Harness**, not relative percentage
increases. The original table includes standard deviations and all baselines.
See [paper results and source data](docs/paper-results.md) for the complete
numeric snapshot and metric definitions. These are the paper's reported
results, not scores from the preparation checks described in this repository.

<details>
<summary>Component ablations and cumulative success from the paper</summary>

Both management components matter. On Qwen3.8-27B, macro-average score falls
from 69.8% to 64.0% without history management, 61.2% without graph management,
and 57.6% for the XML-only variant.

![Paper Table 2: component ablations with Qwen3.8-27B](assets/paper/ablations.png)

The paper also compares cumulative success or score as agent turns increase,
using Qwen3.8-27B across the three benchmarks:

![Paper cumulative-success curves with Qwen3.8-27B](assets/paper/cumulative_success.png)

</details>

## Framework

The model emits working-graph edits and history operations alongside its native
task response. Self-Context applies them before building the next model input;
the harness continues to execute the original tool calls.

![Paper Figure 2: Self-Context pipeline, history management and working-graph edits](assets/paper/method.png)

See [figure and table sources](assets/paper/README.md) for the manuscript
snapshot and export details.

## Quick start

Install Git, Python 3.12 and
[uv](https://docs.astral.sh/uv/getting-started/installation/). On Linux/POSIX,
clone the repository and run the offline fold demo:

```sh
git clone https://github.com/XMUDeepLIT/Self-Context.git
cd Self-Context
uv sync --locked
uv run --no-sync python quick_start.py
```

Dependency installation can require network access; the demo itself is offline.
It runs a deterministic three-turn tool loop through the actual graph and fold
implementation, using a tiny fictional local archive. Inspect the graph updates,
folded turn and final answer. Displayed context token counts are estimates, not
provider-billed tokens. Scripted replies demonstrate engine behavior, not model
reasoning or benchmark performance. No API key, model, dataset or sandbox is needed.

Actual output excerpt (the full run also prints each working graph):

```text
Self-Context demo | offline mock (no network)
Turn 1: retrieve(archive:vale) -> 6803 characters
Fold turn 1: 12384 -> 5273 serialized context characters (exact character count; not model tokens)
Estimated context tokens: 3047 -> 1288 (character-based estimate: ceil(native._size / 4); NOT model tokenizer or billed tokens)
Turn 2: retrieve(archive:larkspur) -> 48 characters
Turn 3: answer
Answer: The River Alder runs through Larkspur, Mira Vale's birthplace.
Usage: offline mock; no model tokens or API charges.
```

To use live model replies instead, explicitly supply an API base and served model:

```sh
uv run --no-sync python quick_start.py \
  --upstream http://127.0.0.1:8000/v1 --model Qwen3.8-27B --provider openai
```

Fold replaces a selected interaction turn $(h_t,a_t,o_t)$ with one summary
message in the critical history. Unfold restores the original turn from the
native history without executing tools again. See
[history management](docs/whole-turn-fold.md) for full recordings and their
validation boundaries.

<details>
<summary>One native protocol turn and the whole-turn placeholder</summary>

This ten-line view shows the demo's second reply and the placeholder sent in
the next request. The first turn's assistant content, native
calls and tool results become one non-executable assistant summary. The
original harness history is unchanged. Turn 1 and `f1` already exist. Unfold
restores the original turn with `<node op="unfold" turns="1"/>` inside `<graph>`.

```text
assistant.content:
<graph>
  <node op="add" id="f2" type="finding" parents="f1" source="archive:vale">Mira Vale was born in Larkspur.</node>
  <node op="fold" turns="1">archive:vale: birthplace Larkspur; retained in f2.</node>
</graph>
assistant.tool_calls:
[{"id":"call_2","type":"function","function":{"name":"retrieve","arguments":"{\"document\": \"archive:larkspur\"}"}}]
next request, folded turn:
{"role":"assistant",
 "content":"[Turn 1 folded by you] archive:vale: birthplace Larkspur; retained in f2. [Original assistant text, reasoning, tool calls and observations hidden. Restore with <node op=\"unfold\" turns=\"1\"/>.]"}
```

</details>

## Use your own agent

Keep your harness; point its SDK at the gateway. Download a local actor tokenizer
first, following [models](docs/models.md). For an OpenAI-compatible provider:

```sh
uv run --no-sync self-context-gateway \
  --upstream http://127.0.0.1:8000/v1 --model Qwen3.8-27B \
  --provider openai --tokenizer /path/to/Qwen3.8-27B-FP8 \
  --port 8700 --log-dir outputs/gateway-openai
```

For an Anthropic provider, set `MODEL_API_KEY` privately and use a new log directory:

```sh
uv run --no-sync self-context-gateway \
  --upstream https://api.anthropic.com/v1 --model "$ANTHROPIC_MODEL" \
  --provider anthropic --max-output-tokens 8192 \
  --tokenizer /path/to/actor-tokenizer --port 8700 \
  --log-dir outputs/gateway-anthropic
```

Both harness formats work with either provider. SDK base URLs intentionally differ:

```python
from openai import OpenAI
from anthropic import Anthropic

openai_client = OpenAI(base_url="http://127.0.0.1:8700/v1", api_key="local-client-key")
anthropic_client = Anthropic(base_url="http://127.0.0.1:8700", api_key="local-client-key")
```

Install the optional Anthropic SDK in your client environment if needed. Set
`GATEWAY_API_KEY=local-client-key` privately to require that client key. Provider
credentials remain separate. Use `--dry-run` to inspect configuration without
requests or writes. See [gateway](docs/gateway.md) for authentication, sessions,
resume, recording and streaming; [protocols](docs/protocols.md) for mappings.

## Reproduce experiments

The offline demo is not a reproduction. Install the full locked environment:

```sh
uv sync --locked --extra data --group dev
uv run --no-sync self-context doctor
uv run --no-sync self-context doctor --benchmark bcp
```

Doctor is read-only. Add `--live` only for explicit service probes; it does not
prepare missing assets or launch experiments. Prepare the
[models](docs/models.md), [datasets](docs/datasets.md),
[baseline runtimes](docs/baselines.md), and [native environments](docs/native-environments.md)
before running. `sh scripts/setup.sh --native` installs the locked developer
and native actor environments, not weights, datasets or sandbox services.

| Scope           | Configurations                                               |
| --------------- | ------------------------------------------------------------ |
| Models          | Qwen3.6-27B-FP8 (`qwen36`), Qwen3.8-27B-FP8 (`qwen38`)       |
| Benchmarks      | BrowseComp-Plus (`bcp`, 830 tasks), Terminal-Bench 2.1 (`tb21`, 89), QwenClawBench v1.1 (`qwenclaw`, 100) |
| Nine methods    | Self-Context, Vanilla, SLA, CLM, SPELL, ACM-Style, Context-Folding, Self-Compacting, MEM1 |
| Three ablations | w/o $\mathcal{T}$ (`Graph-only`), w/o $\mathcal{G}$(`Fold-only`), w/o $\mathcal{T}$ and $\mathcal{G}$(`Flat-XML`) |

Terminal-Bench and QwenClawBench use AgentENV by default. For the Self-Context
method, `NATIVE_BACKEND=docker` selects the host Docker fallback explicitly.
BCP CLM supports host Docker and AgentENV. See
[execution environments](docs/execution-environments.md) for prerequisites and
verified boundaries of AgentENV, DinD and direct Docker.
Context-Folding and MEM1 use inference-time policies. Component licenses and
extra runtime requirements apply.

Use [.env.example](.env.example) as a reference; it is not automatically loaded.
Keep credentials in a private environment file. Wheel users must leave
`SELF_CONTEXT_ROOT` unset for packaged resource discovery. Set model/data/output
paths and endpoints explicitly, for example:

```sh
export MODEL_DIR=/path/to/models/Qwen
export DATA_DIR=/path/to/data
export OUTPUT_DIR=/path/to/new/results
export MODEL_BASE_URL=http://127.0.0.1:8000/v1
export MODEL_API_KEY=EMPTY
export JUDGE_BASE_URL=http://judge-server:8000/v1
export JUDGE_MODEL=Qwen3.8-27B
```

Inspect a plan, then run one task:

```sh
uv run --no-sync self-context run --model qwen38 --benchmark bcp \
  --method self-context --seed 0 --limit 1 --dry-run
uv run --no-sync self-context run --model qwen38 --benchmark bcp \
  --method self-context --seed 0 --limit 1
```

Omit `--limit` for a full benchmark. Run seeds 0, 1 and 2. Existing outputs are
rejected, not silently overwritten. Matrix commands print plans by default:

```sh
uv run --no-sync self-context matrix --kind main > main-matrix.json
uv run --no-sync self-context matrix --kind ablation > ablation-matrix.json
uv run --no-sync python scripts/run_matrix.py --models qwen38 --benchmarks bcp \
  --methods self-context vanilla --seeds 0 --limit 1
# Add --execute to run the selected plans.
```

After three full runs, aggregate their actual verifier grades:

```sh
uv run --no-sync self-context aggregate \
  "$OUTPUT_DIR/qwen38/bcp/self-context/seed-0" \
  "$OUTPUT_DIR/qwen38/bcp/self-context/seed-1" \
  "$OUTPUT_DIR/qwen38/bcp/self-context/seed-2"
```

Smoke runs cannot be aggregated as full benchmark scores. The results above
are a snapshot of the manuscript, not output from the offline demo. See
[aggregation](docs/results.md) for completion and accounting rules and
[running](docs/running.md) for all method identifiers and limits.

### Outputs

A BCP Self-Context run uses this layout; files depend on execution/grading progress:

```text
$OUTPUT_DIR/qwen38/bcp/self-context/seed-0/
├── run.json                 # status, configuration and completion metadata
├── grades.json              # verifier records, after grading
├── usage.json               # actor, management and judge accounting
├── episodes.jsonl           # BCP actor episodes
├── proxy.log                # gateway process log
├── trace.jsonl              # turn summaries
├── trace.full.jsonl.gz      # full trajectory
├── sessions.pkl             # trusted local checkpoint
└── wire/                    # harness and provider HTTP evidence
```

Native methods retain additional harness artifacts. Grade completion, actor exit
and recording completion are independent. Missing usage is unknown, not zero.
Protect logs and checkpoints as sensitive task data. See [trajectories](docs/trajectories.md).

## Project map

```text
src/self_context/          CLI, demo, gateway, protocols and model backends
src/self_context/engine/   unified graph, history and turn pipeline
baselines/                baseline integrations and component licenses
harnesses/                benchmark agents and sandbox transport
configs/                  model settings and separately locked harness environments
scripts/                  preparation, matrix and release tools
provenance/               source references and content manifests
assets/paper/             original paper figure exports and result snapshots
tests/                    offline and integration tests
docs/                     setup, API and experiment guides
```

Graph-only and Fold-only use `ContextProfile` in the same engine, not an import
overlay. See [architecture](docs/architecture.md), [ablations](docs/ablations.md),
[extensions](docs/extensions.md), and [testing](docs/validation.md).

## License and citation

First-party Self-Context code is [Apache-2.0](LICENSE). Bundled components retain
their own licenses and notices in [NOTICE](NOTICE) and [baseline sources](docs/baselines.md).
CLM is CC BY-NC 4.0. The complete bundle is not unrestricted Apache-2.0 software.

See [paper results](docs/paper-results.md) for the manuscript snapshot used here
and [contributing](CONTRIBUTING.md) for development checks and component
source references.
