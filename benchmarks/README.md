# Benchmarks & Baselines

This directory groups all benchmark evaluation adapters, comparison baselines, configuration manifests, and vendored task helpers:

- [`harnesses/`](harnesses/): Native benchmark adapters and sandbox transports for **Terminal-Bench 2.1**, **BrowseComp-Plus**, and **QwenClawBench v1.1** (`native/`, `qwenclawbench/`, `bcp_clm.py`).
- [`baselines/`](baselines/): Comparison context-management methods (**SLA**, **CLM**, **SPELL**, **ACM-Style**, **Context-Folding**, **Self-Compacting**, **MEM1**) and shared policy bridges.
- [`configs/`](configs/README.md): Model checkpoints, auxiliary tokenizers, isolated native SDK environment locks (`environments/`), and SHA-256 provenance manifests (`provenance/`).
- [`vendor/`](vendor/): Vendored BrowseComp-Plus BM25 retrieval and document store helpers.

> **Import compatibility:** Installed wheels and source checkouts expose `harnesses.*` and `baselines.*` via thin namespace shims in [`src/harnesses/`](../src/harnesses/__init__.py) and [`src/baselines/`](../src/baselines/__init__.py), keeping Harbor actor entrypoints unchanged while keeping the repository root clean.
