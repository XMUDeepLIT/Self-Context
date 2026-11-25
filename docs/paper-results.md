# Paper-reported results

This page records the manuscript results used on the repository homepage.
It is a paper snapshot, not a new benchmark run or output from the offline demo.
The models are Qwen3.6-27B and Qwen3.8-27B, evaluated on BrowseComp-Plus
(830 tasks), Terminal-Bench 2.1 (89 tasks), and QwenClawBench v1.1 (100 tasks).

## Main comparison

Each score is a percentage. Parenthesized gains are percentage points over
Vanilla Harness with the same backbone.

| Backbone | Method | BrowseComp-Plus | Terminal-Bench 2.1 | QwenClawBench | Macro average |
|---|---|---:|---:|---:|---:|
| Qwen3.6-27B | Vanilla Harness | 41.6 | 49.4 | 52.3 | 47.8 |
| Qwen3.6-27B | Self-Context | **47.3 (+5.7)** | **53.6 (+4.2)** | **53.2 (+0.9)** | **51.4 (+3.6)** |
| Qwen3.8-27B | Vanilla Harness | 53.1 | 74.2 | 65.0 | 64.1 |
| Qwen3.8-27B | Self-Context | **57.3 (+4.2)** | **82.0 (+7.8)** | **70.2 (+5.2)** | **69.8 (+5.7)** |

Self-Context has the highest macro-average score among the nine evaluated
methods with both backbones. This does not mean it wins every individual
comparison: Context-Folding scores 49.8 on BrowseComp-Plus with Qwen3.6-27B.

The full paper table preserves all baseline results, standard deviations and
interaction-turn counts:

![Paper Table 1](../assets/paper/main_results.png)

Performance is reported as mean and standard deviation over three runs. Macro
scores are the paper's unweighted benchmark averages, not averages over a pooled
task set. The machine-readable snapshot preserves the displayed precision.

## Interaction turns

| Backbone | Benchmark | Vanilla Harness | Self-Context | Reduction |
|---|---|---:|---:|---:|
| Qwen3.6-27B | Terminal-Bench 2.1 | 49.4 | 40.1 | 18.8% |
| Qwen3.6-27B | QwenClawBench | 11.7 | 9.6 | 17.9% |
| Qwen3.8-27B | Terminal-Bench 2.1 | 49.3 | 33.6 | 31.8% |
| Qwen3.8-27B | QwenClawBench | 17.1 | 12.8 | 25.1% |

Reduction is `(Vanilla turns - Self-Context turns) / Vanilla turns` using the
printed means. BrowseComp-Plus instead uses more turns: 15.9 to 17.5 with
Qwen3.6-27B, and 14.5 to 15.4 with Qwen3.8-27B. Turn counts do not measure
model calls, tokens, latency or total inference cost.

## Component ablations

With Qwen3.8-27B, the full configuration has a 69.8 macro-average score.
Removing history management gives 64.0; removing graph management gives 61.2;
removing both while retaining XML action formatting gives 57.6.

![Paper Table 2](../assets/paper/ablations.png)

The XML-only variant also changes action formatting, so it is not solely a test
of removing graph and history state.

## Cumulative success

The paper plots cumulative success or score against agent turns for all nine
methods with Qwen3.8-27B:

![Paper cumulative-success curves](../assets/paper/cumulative_success.png)

## Sources and reproduction

- [Numeric snapshot](../assets/paper/results.json): all main and ablation rows.
- [Original main table LaTeX](../assets/paper/source_main_results.tex).
- [Original ablation table LaTeX](../assets/paper/source_ablation_study.tex).
- [Image provenance](../assets/paper/provenance.json): manuscript commit and hashes.
- [Figure export notes](../assets/paper/README.md).
- [Full-run aggregation rules](results.md).
- [Model, data and run preparation](running.md).

Figures and tables were exported directly from the manuscript. The source
repository and evaluation code were not modified to produce these images.
