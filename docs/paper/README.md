# Paper figures and result snapshots

**English** | [简体中文](../zh/paper/README.md)

These files reproduce the Self-Context manuscript at commit
`087f541f5357ea3e14307b498537be0e2a18f2ee`.

| File | Manuscript source |
|---|---|
| [intro.png](intro.png) | Figure 1, `figure/intro.pdf` |
| [method.png](method.png) | Figure 2, `figure/method.pdf` |
| [main_results.png](main_results.png) | Table 1, rendered from [the original LaTeX](source_main_results.tex) |
| [ablations.png](ablations.png) | Table 2, rendered from [the original LaTeX](source_ablation_study.tex) |
| [cumulative_success.png](cumulative_success.png) | Appendix cumulative-success figure, `figure/analyse_cumulative_success.pdf` |

Figures are direct 288 dpi PNG exports of the paper PDFs. Tables are crops of
the compiled manuscript, including their captions. Nothing was redrawn,
recolored or relabeled. The paper repository was not modified.

[provenance.json](provenance.json) records source hashes, image hashes, rendering
scale and table crop coordinates. [results.json](results.json) transcribes all
18 main-result rows and four ablation rows from the two LaTeX snapshots. It also
records gains over Vanilla Harness calculated from the displayed means.

Scores are percentages; score gains are percentage points. Turn reductions are
relative percentages calculated from the reported interaction-turn means.
They do not measure token use, latency or total inference cost. Benchmark
completion and aggregation rules remain in [the results guide](../results.md).
