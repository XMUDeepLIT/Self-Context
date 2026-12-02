# 配置目录

[English](README.md) | **简体中文**

随 Self-Context 一并发布的静态配置清单、隔离环境锁文件与溯源记录：

- [`models.json`](models.json)：基座模型标识符、默认上下文窗口与采样参数配置。
- [`tokenizers.json`](tokenizers.json)：用于精确窗口计数与基线控制器的分词器锁定版本。
- [`native/mini_swe.yaml`](native/mini_swe.yaml)：面向 Terminal-Bench 2.1 的原生 `mini-swe-agent` 行动体配置模板。
- [`environments/`](environments/)：面向 Harbor `0.20.0`（`native/`）与 CLM Harbor `0.16.1`（`clm/`）的独立 `pyproject.toml` 与 `uv.lock` 定义。
- [`provenance/`](provenance/)：SHA-256 文件清单与实现边界说明，涵盖对比基线（[`baseline_sources.json`](provenance/baseline_sources.json)）、BrowseComp-Plus 辅助组件（[`bcp_sources.json`](provenance/bcp_sources.json)）、原生运行框架（[`native_sources.json`](provenance/native_sources.json)）、整轮折叠协议（[`whole-turn-fold.md`](provenance/whole-turn-fold.md)）、Docker 后端一致性（[`native-docker-backend.md`](provenance/native-docker-backend.md)）以及 Terminal-Bench 行动体固件核验（[`tb-actor-fixtures.md`](provenance/tb-actor-fixtures.md)）。
