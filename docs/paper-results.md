# Paper-reported results

**English** | [简体中文](zh/paper-results.md)

Summary of the evaluation results reported in
[arXiv:2612.01681](https://arxiv.org/abs/2612.01681) across **Qwen3.6-27B** and
**Qwen3.8-27B** on **BrowseComp-Plus** (830 search tasks), **Terminal-Bench 2.1**
(89 code tasks), and **QwenClawBench v1.1** (100 working tasks).

## Main comparison

Scores are percentages (mean over three runs). Parenthesized gains are
percentage points relative to Vanilla Harness on the same backbone.

| Backbone | Method | Search: BrowseComp-Plus | Code: Terminal-Bench 2.1 | Working: QwenClawBench v1.1 | Macro Avg. |
|---|---|---:|---:|---:|---:|
| Qwen3.6-27B | Vanilla Harness | 41.6 | 49.4 | 52.3 | 47.8 |
| Qwen3.6-27B | Self-Context (Ours) | **47.3 (+5.7)** | **53.6 (+4.2)** | **53.2 (+0.9)** | **51.4 (+3.6)** |
| Qwen3.8-27B | Vanilla Harness | 53.1 | 74.2 | 65.0 | 64.1 |
| Qwen3.8-27B | Self-Context (Ours) | **57.3 (+4.2)** | **82.0 (+7.8)** | **70.2 (+5.2)** | **69.8 (+5.7)** |

Self-Context achieves the highest macro-average score among all nine evaluated
methods (`Vanilla Harness`, `Mem1`, `Spell`, `SLA`, `Self-Compact`,
`Context-Folding`, `CLM`, `ACM`, and `Self-Context`) on both backbones.

![Paper Table 1](paper/main_results.png)

Macro averages are unweighted averages across the three benchmarks.

## Interaction turns

| Backbone | Benchmark | Vanilla Harness | Self-Context | Reduction |
|---|---|---:|---:|---:|
| Qwen3.6-27B | Terminal-Bench 2.1 | 49.4 | 40.1 | 18.8% |
| Qwen3.6-27B | QwenClawBench v1.1 | 11.7 | 9.6 | 17.9% |
| Qwen3.8-27B | Terminal-Bench 2.1 | 49.3 | 33.6 | 31.8% |
| Qwen3.8-27B | QwenClawBench v1.1 | 17.1 | 12.8 | 25.1% |

Reduction is `(Vanilla turns - Self-Context turns) / Vanilla turns` from Table 1
means. On BrowseComp-Plus, Self-Context uses slightly more turns than Vanilla
Harness (17.5 vs. 15.9 on Qwen3.6-27B; 15.4 vs. 14.5 on Qwen3.8-27B) as it
verifies multi-hop hypotheses rather than terminating prematurely.

## Component ablations

On Qwen3.8-27B (Table 2), full `Self-Context` reaches a **69.8%** macro average:
- `w/o` $\mathcal{T}$ (without history management, `graph-only`): **64.0%**
- `w/o` $\mathcal{G}$ (without graph management, `fold-only`): **61.2%**
- `w/o` $\mathcal{T}$ `and` $\mathcal{G}$ (retaining XML `<commit>`, `flat-xml`): **57.6%**

![Paper Table 2](paper/ablations.png)

## Cumulative success

The paper plots cumulative success or score against agent turns for all nine
methods with Qwen3.8-27B:

![Paper cumulative-success curves](paper/cumulative_success.png)

## Sources and reproduction

- [Numeric snapshot](paper/results.json): all main and ablation rows.
- [Original main table LaTeX](paper/source_main_results.tex).
- [Original ablation table LaTeX](paper/source_ablation_study.tex).
- [Image provenance](paper/provenance.json): manuscript commit and hashes.
- [Figure export notes](paper/README.md).
- [Full-run aggregation rules](results.md).
- [Model, data and run preparation](running.md).

Figures and tables were exported directly from the manuscript. The source
repository and evaluation code were not modified to produce these images.
