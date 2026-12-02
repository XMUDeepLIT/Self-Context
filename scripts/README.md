# Scripts Overview

**English** | [简体中文](README_zh.md)

Utility scripts are grouped by workflow stage. Run Python scripts through `uv run --no-sync python scripts/<name>.py --help` from a source checkout.

## Environment and Release Packaging

- [`setup.sh`](setup.sh): Bootstrap the locked Python 3.12 developer environment (pass `--native` to also sync isolated Harbor environments).
- [`setup_native.sh`](setup_native.sh): Sync `benchmarks/configs/environments/native` and `benchmarks/configs/environments/clm`.
- [`check_release.py`](check_release.py): Scan the source tree for accidental credentials, weights, or private paths before packaging.
- [`release_build.py`](release_build.py): Setuptools `build_py` and `sdist` hooks defining the explicit release file catalog used by [`setup.py`](../setup.py).

## Model, Tokenizer, and Baseline Preparation

- [`download_models.py`](download_models.py): Download backbone checkpoints into the local model directory.
- [`download_tokenizers.py`](download_tokenizers.py): Fetch pinned actor and baseline tokenizers.
- [`adopt_model.py`](adopt_model.py) / [`validate_model.py`](validate_model.py): Register and verify local model checkpoints.
- [`vendor_baselines.py`](vendor_baselines.py): Verify SHA-256 provenance of bundled baseline adapters or fetch external CLM/Spell checkouts.

## Benchmark Staging and Readiness Checks

- [`prepare_bcp.py`](prepare_bcp.py) / [`check_bcp.py`](check_bcp.py): Prepare and verify BrowseComp-Plus corpus indexes and task manifests.
- [`prepare_native.py`](prepare_native.py) / [`check_native.py`](check_native.py): Stage and verify Terminal-Bench 2.1 and QwenClawBench task profiles.

## Serving, Execution, and Runtime Probes

- [`serve_model.sh`](serve_model.sh): Launch an upstream OpenAI-compatible model server.
- [`serve_gateway.py`](serve_gateway.py): Launch the Self-Context gateway for experiment runs.
- [`serve_window_gate.py`](serve_window_gate.py): Run the exact token-window accounting sidecar.
- [`run_matrix.py`](run_matrix.py): Execute or inspect main and ablation experiment matrices.
- [`validate_gpu_portability.py`](validate_gpu_portability.py): Optional single-GPU Hugging Face inference probe through the gateway.
- [`verify_spell_retention_jvm.py`](verify_spell_retention_jvm.py): Offline loopback verification for Spell JVM journaling and cancellation cleanup.
