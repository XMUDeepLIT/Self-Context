# 脚本概览

[English](README.md) | **简体中文**

工具脚本按工作流阶段分组。在源码检出目录下，可通过 `uv run --no-sync python scripts/<name>.py --help` 运行各 Python 脚本。

## 环境初始化与发布打包

- [`setup.sh`](setup.sh)：初始化锁定的 Python 3.12 开发环境（传入 `--native` 可同时同步隔离的 Harbor 运行环境）。
- [`setup_native.sh`](setup_native.sh)：同步 `benchmarks/configs/environments/native` 与 `benchmarks/configs/environments/clm` 环境。
- [`check_release.py`](check_release.py)：打包前扫描源码树，排查误入的凭据、模型权重或私有路径。
- [`release_build.py`](release_build.py)：Setuptools `build_py` 与 `sdist` 构建钩子，定义 [`setup.py`](../setup.py) 使用的显式发布文件清单。

## 模型、分词器与基线准备

- [`download_models.py`](download_models.py)：将基座模型检查点下载至本地模型目录。
- [`download_tokenizers.py`](download_tokenizers.py)：拉取锁定版本的行动模型与基线辅助分词器。
- [`adopt_model.py`](adopt_model.py) / [`validate_model.py`](validate_model.py)：注册并校验已有的本地模型检查点。
- [`vendor_baselines.py`](vendor_baselines.py)：校验内置基线适配器的 SHA-256 溯源完整性，或拉取外部 CLM / Context-Folding 检出目录。

## 基准测试准备与就绪检查

- [`prepare_bcp.py`](prepare_bcp.py) / [`check_bcp.py`](check_bcp.py)：构建并校验 BrowseComp-Plus 语料索引与任务清单。
- [`prepare_native.py`](prepare_native.py) / [`check_native.py`](check_native.py)：准备并校验 Terminal-Bench 2.1 与 QwenClawBench 任务配置档案（profile）。

## 模型服务、实验运行与运行时探针

- [`serve_model.sh`](serve_model.sh)：启动上游 OpenAI 兼容模型推理服务。
- [`serve_gateway.py`](serve_gateway.py)：为实验运行启动 Self-Context 网关。
- [`serve_window_gate.py`](serve_window_gate.py)：运行精确 token 窗口统计与限流边车服务（window gate）。
- [`run_matrix.py`](run_matrix.py)：执行或查看主实验与消融实验矩阵。
- [`validate_gpu_portability.py`](validate_gpu_portability.py)：通过网关执行可选的单卡 Hugging Face 推理可移植性探针。
- [`verify_spell_retention_jvm.py`](verify_spell_retention_jvm.py)：离线回环验证 Spell JVM 日志持久化与取消清理流程。
