# Benchmarks & Baselines

**English** | [简体中文](README_zh.md)

This directory groups all benchmark evaluation adapters, comparison baselines, configuration manifests, and vendored task helpers:

- [`harnesses/`](harnesses/): Native benchmark adapters and sandbox transports for **BrowseComp-Plus** (search), **Terminal-Bench 2.1** (code), and **QwenClawBench v1.1** (working) (`native/`, `qwenclawbench/`, `bcp_clm.py`).
- [`baselines/`](baselines/): Comparison context-management methods (**SLA**, **CLM**, **Spell**, **ACM**, **Context-Folding**, **Self-Compact**, **Mem1**) and shared policy bridges.
- [`configs/`](configs/README.md): Model checkpoints, auxiliary tokenizers, isolated native SDK environment locks (`environments/`), and SHA-256 provenance manifests (`provenance/`).
- [`vendor/`](vendor/): Vendored BrowseComp-Plus BM25 retrieval and document store helpers.

> **Import compatibility:** Installed wheels and source checkouts expose `harnesses.*` and `baselines.*` via thin namespace shims in [`src/harnesses/`](../src/harnesses/__init__.py) and [`src/baselines/`](../src/baselines/__init__.py), keeping Harbor actor entrypoints unchanged while keeping the repository root clean.

## Upstream Code Attribution & Licenses

Every third-party benchmark adapter, task grader, and baseline implementation under `benchmarks/` is pinned to an upstream revision and retains its upstream license:

| Component | Upstream Repository | Pinned Revision / Version | License | Notice / License File |
|---|---|---|---|---|
| **Harbor** | [laude-institute/harbor](https://github.com/laude-institute/harbor) | `v0.20.0` / `v0.16.1` | Apache-2.0 | [`harnesses/licenses/Harbor-Apache-2.0.txt`](harnesses/licenses/Harbor-Apache-2.0.txt) |
| **mini-SWE-agent** | [SWE-agent/mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) | `v2.4.6` | MIT | [`harnesses/NOTICE.md`](harnesses/NOTICE.md) |
| **QwenClawBench** | [SKYLENAGE-AI/QwenClawBench](https://github.com/SKYLENAGE-AI/QwenClawBench) | `ca8af7f914f76082b4c27c21481da2495a5d5125` | MIT | [`harnesses/licenses/QwenClawBench-MIT.txt`](harnesses/licenses/QwenClawBench-MIT.txt) |
| **BrowseComp-Plus** | [texttron/BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus) | `arXiv:2508.06600` | MIT (dataset card) | [`vendor/bcp/NOTICE.md`](vendor/bcp/NOTICE.md) |
| **SLA** | [Alex-q-z/stateless-language-agents](https://github.com/Alex-q-z/stateless-language-agents) | `1271183f6c73729d0c5e1602e12951fba59cf657` | Paper reference | [`../docs/baselines.md`](../docs/baselines.md) |
| **CLM** | [facebookresearch/context-language-models](https://github.com/facebookresearch/context-language-models) | `648a48b2b2305624b58204288367026823911828` | CC BY-NC 4.0 | [`baselines/clm/LICENSE`](baselines/clm/LICENSE) |
| **Spell** | [lukejoconnor/spell](https://github.com/lukejoconnor/spell) | `29cc920158124747022a6e5bc607c59ffd1e89ff` | MIT | [`baselines/spell/upstream/LICENSE`](baselines/spell/upstream/LICENSE) |
| **ACM** | [lixiaochuan2020/agentic-context-management](https://github.com/lixiaochuan2020/agentic-context-management) | `f06f90e728af8580a4515812425c1620144145a2` | MIT | [`baselines/acm/LICENSE`](baselines/acm/LICENSE) |
| **Context-Folding** | [sunnweiwei/FoldAgent](https://github.com/sunnweiwei/FoldAgent) | `58a2d6964ecebe99940529eace50a0558901b8a5` | Apache-2.0 | [`baselines/folding/upstream/LICENSE`](baselines/folding/upstream/LICENSE) |
| **Self-Compact** | [tianjianl/selfcompact](https://github.com/tianjianl/selfcompact) | `12958172dacb77e71883d189b40638f693cd20de` | MIT | [`baselines/selfcompact/official/selfcompact/LICENSE`](baselines/selfcompact/official/selfcompact/LICENSE) |
| **Mem1** | [MIT-MI/MEM1](https://github.com/MIT-MI/MEM1) | `7571dccad9cbabc95ac7f46de4998e48a5472a19` | MIT | [`baselines/mem1/official/mem1_public/LICENSE`](baselines/mem1/official/mem1_public/LICENSE) |

Run `python scripts/vendor_baselines.py --verify` from the repository root to verify SHA-256 integrity across all vendored baseline snapshots against [`configs/provenance/baseline_sources.json`](configs/provenance/baseline_sources.json).
