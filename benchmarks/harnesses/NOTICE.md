# Harness attribution

## Harbor and mini-swe-agent

The native mini-swe, bounded shell, AgentENV, offline installer and ACM adapters
derive from Harbor, mini-swe-agent and project-local agent adapters. Harbor is
Apache-2.0 licensed; see `licenses/Harbor-Apache-2.0.txt`. Dependency versions and
required package resources are listed in `../configs/provenance/native_sources.json`.

## QwenClawBench

The task loader, workspace helpers, runner and grader derive from
https://github.com/SKYLENAGE-AI/QwenClawBench.git at
`ca8af7f914f76082b4c27c21481da2495a5d5125`, with local transport and delegation
adapters. QwenClawBench is MIT licensed, copyright 2026 PinchBench and 2026
QwenClawBench Alibaba Qwen Team. See `licenses/QwenClawBench-MIT.txt` and the
patch under `qwenclawbench/patches/`.

## CLM

The BCP task adapter and shell-tool skill derive from the CLM integration.
CLM uses CC BY-NC 4.0. Retain the license and notices in `../baselines/clm/`
with its source, patches and skills.

## Project adapters

Local adapters provide sandbox transport, offline runtime installation, policy
payload staging and result extraction. Component licenses are listed alongside
the corresponding sources.
