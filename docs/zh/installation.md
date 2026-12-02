# 安装指南

[English](../installation.md) | **简体中文**

请在 Linux/POSIX 系统上使用 Python 3.12。网关会话检查点依赖 `fcntl` 文件锁，且原生环境初始化与启动脚本需要 POSIX shell。不支持原生 Windows Python 环境；Windows 用户请使用 WSL 等 Linux 环境。

源码归档包（sdist）与 wheel 分发包均内置了核心运行时、静态配置、基线载荷、评测基准适配器、工具脚本与文档。模型权重与评测数据集需另行下载。

## 单命令环境初始化

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，随后在源码根目录下运行：

```sh
uv sync --locked --extra data --group dev
```

等价封装脚本为 `sh scripts/setup.sh`。`uv` 会读取 `.python-version`、选用 Python 3.12（本地缺失时自动下载）并创建 `.venv`。上述两个命令均不会下载模型权重或数据集、不会启动任何后台服务，也不会自动加载 `.env`。运行实验时请在当前 shell 中显式导出所需密钥。

`data` 额外依赖组安装数据处理与分词器相关依赖；`dev` 依赖组安装 Pyink、Ruff、Pylint、pytest、打包工具、上游 SDK 测试依赖及 Harbor 0.20.0。可通过 `uv run --no-sync` 调用工具，或在 POSIX 系统中执行 `. .venv/bin/activate` 激活虚拟环境，无需安装 Conda。

## 从源码归档安装

```sh
tar -xzf self_context-0.1.0.tar.gz
cd self_context-0.1.0
uv sync --locked --extra data --group dev
uv run --no-sync self-context --help
make test
```

若在其他工作目录调用该源码环境，请将 `SELF_CONTEXT_ROOT` 设为解压后的绝对目录路径。源码模式下，`MODEL_DIR`、`DATA_DIR` 与 `OUTPUT_DIR` 默认分别指向该根目录下的 `models`、`data` 与 `outputs`。

## 从 Wheel 安装

```sh
uv venv --python 3.12 /path/to/venv
uv pip install --python /path/to/venv/bin/python --no-compile \
  '/path/to/self_context-0.1.0-py3-none-any.whl[data]'
. /path/to/venv/bin/activate
mkdir -p /path/to/work
cd /path/to/work
unset SELF_CONTEXT_ROOT
self-context matrix > matrix.json
RELEASE_ROOT="$(python -m self_context.resources)"
python "$RELEASE_ROOT/scripts/download_models.py" --help
python "$RELEASE_ROOT/scripts/prepare_native.py" --help
PYTHONDONTWRITEBYTECODE=1 python "$RELEASE_ROOT/scripts/vendor_baselines.py" --verify
```

`--no-compile` 可避免在内置基线源码目录内生成 `.pyc` 字节码从而触发完整性校验告警；原生启动环境同样会自动设置 `PYTHONDONTWRITEBYTECODE=1`。

请将 wheel 包内的资源目录视为只读目录。wheel 安装模式下，`models`、`data` 与 `outputs` 默认位于当前工作目录下，而非写入 `site-packages`。跨多条命令协作时建议显式导出绝对路径：

```sh
export MODEL_DIR=/path/to/models/Qwen
export DATA_DIR=/path/to/data
export OUTPUT_DIR=/path/to/outputs
```

其他专题指南中涉及的工具脚本均可通过 `$RELEASE_ROOT/scripts/...` 调用。若需使用独立的 Python 解释器运行内置原生模块，请将 `PYTHONPATH` 的作用域限定在该单条命令内：

```sh
NATIVE_PYTHON=/path/to/native-runtime/bin/python
PYTHONPATH="$RELEASE_ROOT:$RELEASE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  "$NATIVE_PYTHON" -m harnesses.qwenclawbench --help
```

切勿将该 `PYTHONPATH` 全局导出覆盖已安装的客户端环境。通过 wheel 自动发现内置资源时请保持 `SELF_CONTEXT_ROOT` 未设置（unset）；仅在显式指定包含 `pyproject.toml` 的源码根目录时才设置该变量。如需重新生成源码资产，请仅在解压后的源码目录中操作。

## 基准运行时依赖

各基准运行环境需单独准备：详见[原生已安装智能体启动](native-launch.md)、[基线方法](baselines.md)、[AgentENV 配置](agentenv.md)与 [BrowseComp-Plus CLM](bcp-clm.md)。原生行动体使用 Harbor 0.20.0，而 CLM 需要独立的 Harbor 0.16.1 环境。执行 `sh scripts/setup.sh --native` 可一键创建这两个带 E2B 支持的锁定虚拟环境；解释器路径配置详见[原生运行环境](native-environments.md)。

在离线或受限网络机器上，请提前准备包含全部锁定依赖 wheel 以及 `setuptools`/`wheel` 构建后端的本地 wheelhouse 目录：

```sh
sh scripts/setup.sh --native --wheelhouse /supplied/wheelhouse
```

安装脚本会从原封未动的锁文件中导出带哈希的依赖列表，先执行 `uv pip sync --require-hashes --no-index --offline` 安装，再通过 `uv sync --locked --offline` 复核结果，绝不会直接拷贝其他环境的 `site-packages`。可编辑构建所需的构建后端同样从该 wheelhouse 获取（构建系统依赖已在 `pyproject.toml` 中独立声明）。

Terminal-Bench 2.1 任务包与离线运行时资产需在本地单独提供。本 Python 包不会自动安装大模型推理引擎、虚拟机服务、容器镜像或 Java/Clojure 运行时。

## 构建分发包

在干净的源码根目录下运行：

```sh
uv sync --locked --extra data --group dev
uv run --no-sync python -m build --outdir /path/to/distributions
```

构建过程会自动排除缓存目录、实验输出、模型权重、数据集与私有环境变量文件，同时完整打包 `.env.example` 及全部第三方 `LICENSE`/`NOTICE` 文件。自研代码采用 Apache-2.0 许可证，第三方组件保留各自原始许可证（其中 CLM 为 CC BY-NC 4.0，相关条款对该内置组件持续有效）。
