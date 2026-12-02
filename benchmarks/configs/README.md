# Configuration Directory

**English** | [简体中文](README_zh.md)

Static configuration manifests, environment locks, and provenance records shipped with Self-Context:

- [`models.json`](models.json): Backbone model identifiers, default context windows, and sampling parameters.
- [`tokenizers.json`](tokenizers.json): Tokenizer revision pins for exact window counting and baseline controllers.
- [`native/mini_swe.yaml`](native/mini_swe.yaml): Native `mini-swe-agent` actor template for Terminal-Bench 2.1.
- [`environments/`](environments/): Isolated `pyproject.toml` and `uv.lock` definitions for Harbor `0.20.0` (`native/`) and CLM Harbor `0.16.1` (`clm/`).
- [`provenance/`](provenance/): SHA-256 inventories and implementation boundary records for baselines ([`baseline_sources.json`](provenance/baseline_sources.json)), BrowseComp-Plus helpers ([`bcp_sources.json`](provenance/bcp_sources.json)), native harnesses ([`native_sources.json`](provenance/native_sources.json)), whole-turn folding ([`whole-turn-fold.md`](provenance/whole-turn-fold.md)), Docker backend parity ([`native-docker-backend.md`](provenance/native-docker-backend.md)), and Terminal-Bench actor fixtures ([`tb-actor-fixtures.md`](provenance/tb-actor-fixtures.md)).
