# Documentation Index

**English** | [简体中文](zh/README.md)

Start with the root [README](../README.md) for the offline quick start and gateway usage, then follow the topic guides below.

## Getting Started and Gateway

- [Installation](installation.md): Python 3.12, `uv`, wheel installation, and isolated baseline environments.
- [Gateway](gateway.md): Running `self-context-gateway` with OpenAI and Anthropic SDKs, credentials, recording, and session resume.
- [Protocols](protocols.md): Request/response codecs and cross-provider translation rules.
- [Context Windows](context-windows.md): Window counting, reserve margins, and safeguard behavior.

## Engine and Architecture

- [Architecture](architecture.md): Layering across codecs, model backends, working graph, and history management.
- [Whole-Turn Fold and Unfold](whole-turn-fold.md): Protocol and runtime semantics for folding and restoring interaction turns $(h_t, a_t, o_t)$.
- [Shared Implementation Ownership](code-structure.md): Canonical module boundaries across `self_context`, `harnesses`, and `baselines`.
- [Extensions](extensions.md): Adding custom context profiles, harnesses, or upstream providers.

## Benchmarks and Execution Environments

- [Datasets](datasets.md): Dataset preparation and storage layout.
- [Models](models.md): Backbone checkpoints (`Qwen3.6-27B-FP8`, `Qwen3.8-27B-FP8`), judge models, and local tokenizers.
- [BrowseComp-Plus](browsecomp-plus.md): Search benchmark setup, BM25 corpus service, and evaluation.
- [Terminal-Bench 2.1](terminal-bench.md): Code benchmark setup, Harbor actor configuration, and task verifiers.
- [QwenClawBench](qwenclawbench.md): Workspace benchmark setup, OpenClaw runner, and rubric/automated grading.
- [Execution Environments](execution-environments.md): Choosing between AgentENV and explicit host Docker (`NATIVE_BACKEND=docker`).
- [AgentENV](agentenv.md): Remote sandbox provisioning for Terminal-Bench and QwenClawBench.
- [Native Environments](native-environments.md): Isolated Harbor SDK virtual environments.
- [Native Launch](native-launch.md): Job staging, port forwarding, and sandbox lifecycle.

## Baselines and Ablations

- [Baselines](baselines.md): Setup and adapter notes for Vanilla, Mem1, Self-Compact, Context-Folding, ACM, CLM, SLA, and Spell.
- [BrowseComp-Plus CLM](bcp-clm.md): Staged retrieval skills and budget gates for CLM on BrowseComp-Plus.
- [Spell Retention](spell-retention.md): JVM response synchronization, EDN journaling, and cancellation cleanup for Spell.
- [Ablations](ablations.md): `ContextProfile` switches for `graph-only`, `fold-only`, and `flat-xml`.

## Paper Reproduction, Results, and Validation

- [Running Experiments](running.md): Dry-run checks, smoke runs, and full 3-seed evaluation matrices.
- [Result Aggregation](results.md): Grading verification and multi-run score/turn aggregation.
- [Paper-Reported Results](paper-results.md): Summary tables and metrics reported in the manuscript.
- [Paper Figures and Snapshots](paper/README.md): High-resolution figure exports, LaTeX table sources, and [`results.json`](paper/results.json).
- [Trajectories](trajectories.md): Wire journals, turn traces, and post-run recording checks.
- [Testing and Validation](validation.md): Formatting, linting, release hygiene, wheel checks, and optional GPU portability probe.
