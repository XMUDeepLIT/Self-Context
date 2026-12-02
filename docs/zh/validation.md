# 测试与验证

[English](../validation.md) | **简体中文**

## 离线检查

安装锁定的开发环境并一键运行全部检查：

```sh
uv sync --locked --extra data --group dev
make check
```

也可按需单独执行 `make format-check`、`make lint`、`make pylint` 与 `make test`，或运行 `make format` 自动格式化代码。项目采用 80 列行宽与 4 空格缩进的 Pyink；Ruff 检查 Google 风格文档字符串（对 pytest 测试函数启用文档字符串豁免）；Pylint 使用 `.pylintrc` 中的 Google 代码规范配置检查 `src/self_context` 与 `src/self_context/engine`。内置的上游第三方源码快照已在 `pyproject.toml` 中按精确路径排除在自研代码格式化与 Ruff 检查之外。

离线测试全面覆盖工作图（$G_t$）操作、上下文组装重构、消息协议编解码器、模型后端、流式传输、轨迹录制、数据集处理、实验启动命令与结果聚合。开发环境已内置 Harbor 以支持原生 SDK 导入测试；所有离线测试均无需模型权重、GPU、虚拟机或在线模型/裁判服务。CLM 与 Spell 的生产运行依赖位于各自独立的原生虚拟环境中，详见[基线方法](baselines.md)。

## 发布合规扫描（Release Hygiene）

构建分发包前，请扫描源码树以排查误入的凭据及私有/运行时生成产物（扫描器绝不会在终端打印疑似凭据明文）：

```sh
python -B scripts/check_release.py
```

构建源码归档包后请在解压目录下再次运行该扫描；CI 会同时检查源码树与源码归档清单。注意：启发式正则扫描不能替代人工审计，正式发布前仍需逐项复核打包文件清单与第三方许可证声明。

## 全新环境安装验证

构建分发包后，在临时目录解压源码归档并创建全新本地虚拟环境执行完整检查：

```sh
uv run --no-sync python -m build
SOURCE_CHECK=$(mktemp -d)
tar -xzf dist/self_context-0.1.0.tar.gz -C "$SOURCE_CHECK"
(cd "$SOURCE_CHECK/self_context-0.1.0" && \
  uv sync --locked --extra data --group dev && make check)
```

随后将 wheel 安装到另一个独立虚拟环境中，并在脱离源码检出目录的位置验证 CLI 与资源发现：

```sh
WHEEL=$(realpath dist/self_context-0.1.0-py3-none-any.whl)
WHEEL_CHECK=$(mktemp -d)
uv venv --python 3.12 "$WHEEL_CHECK/venv"
uv pip install --python "$WHEEL_CHECK/venv/bin/python" --no-compile \
  "${WHEEL}[data]"
(cd "$WHEEL_CHECK" && \
  env -u SELF_CONTEXT_ROOT "$WHEEL_CHECK/venv/bin/self-context" --help && \
  env -u SELF_CONTEXT_ROOT "$WHEEL_CHECK/venv/bin/self-context" matrix --kind main)
```

原生模块导入校验请使用对应基线环境的解释器执行，详见[安装指南](installation.md)。CI 流水线会自动执行离线检查、源码归档解压测试与全新 wheel 安装验证。

## 可选单卡 GPU 可移植性探针

`scripts/validate_gpu_portability.py` 通过进程内 HTTPX 传输层驱动 Self-Context 网关，执行端到端的本地 Hugging Face 模型推理冒烟验证。请在安装了支持 CUDA 的 PyTorch / Transformers、Accelerate 及可选 `bitsandbytes`（用于 `--load-in-8bit`）的独立 Linux GPU 环境中运行：

```sh
python scripts/validate_gpu_portability.py \
  --repo-dir "$PWD" \
  --model-dir /path/to/local/checkpoint \
  --output-dir /path/to/private/new-gpu-evidence \
  --load-in-8bit --max-new-tokens 768
```

若在已安装 wheel 的环境中运行，请省略 `--repo-dir` 并通过 `RELEASE_ROOT="$(python -m self_context.resources)"` 定位包内脚本。`--model-dir`（本地模型检查点）与 `--output-dir`（全新或空目录）均为必填项。

该探针会自动验证模型生成的 `<graph>` `add` 操作、网关工作图状态更新、轨迹日志落盘以及独立的两轮整轮 `fold`/`unfold` 往返恢复，并将 `report.json` 与私有会话产物写入 `--output-dir`。请妥善保护输出目录权限，切勿加载不受信任的 `pickle` 检查点。

## 在线联调检查（Live Checks）

显式准备好模型推理服务、数据集与沙箱配置档案后，指定独立输出根目录先做空跑预检与单任务联调：

```sh
uv run --no-sync self-context run --model qwen38 --benchmark bcp \
  --method self-context --seed 0 --limit 1 --dry-run
uv run --no-sync self-context run --model qwen38 --benchmark bcp \
  --method self-context --seed 0 --limit 1
```

运行完成后请分别核对原始验证器输出、行动体退出状态与轨迹录制状态；使用[结果汇总与聚合](results.md)检查评分与用量，使用[轨迹与日志](trajectories.md)检查捕获的底层调用。正式运行全量基准评测时去掉 `--limit`，并按[实验运行指南](running.md)选择对应的实验矩阵。
