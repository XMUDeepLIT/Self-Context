# 原生行动体运行环境

[English](../native-environments.md) | **简体中文**

原生基准行动体使用两个相互独立的 `uv` 子项目。在主 Self-Context 环境之外，可从解压后的发布包或源码检出目录运行以下命令一键安装：

```sh
scripts/setup_native.sh
```

该脚本会分别为两个子项目执行 `uv sync --locked`（要求 `uv` 0.13.9 及以上版本，默认选用 Python 3.12，本地缺失时 `uv` 可自动下载）。若需指定本地已有的兼容解释器，或仅安装其中一个环境配置：

```sh
scripts/setup_native.sh --only native --python /path/to/python3.12
scripts/setup_native.sh --only clm --python /path/to/python3.12
```

`--only` 仅接受 `native` 或 `clm`，省略时同时安装两者。脚本可在任意当前工作目录下调用，且即使调用方设置了 `UV_PROJECT_ENVIRONMENT`，也始终在下表固定路径下创建虚拟环境。脚本不会修改当前交互式 shell 的激活状态、不会改动 `.env`，也不会向父 shell 导出启动变量。

若从旧版顶层行动体环境升级，请直接重新运行安装脚本，切勿手动搬移旧的 `.venv` 目录，并将 `NATIVE_PYTHON` 与 `CLM_PYTHON` 更新为脚本新打印的路径。

## 环境配置对照

| 子项目路径 | 相对于发布根目录的解释器路径 | 已安装的行动体 SDK |
| --- | --- | --- |
| `benchmarks/configs/environments/native` | `benchmarks/configs/environments/native/.venv/bin/python` | `harbor[e2b]==0.20.0`、`e2b==2.64.0`、`mini-swe-agent==2.4.6` |
| `benchmarks/configs/environments/clm` | `benchmarks/configs/environments/clm/.venv/bin/python` | `harbor[e2b]==0.16.1`、`e2b==2.64.0` |

## 离线安装

若已准备好本地 wheel 目录，可传入 `--wheelhouse`：

```sh
scripts/setup_native.sh --wheelhouse /path/to/wheelhouse \
  --python /path/to/python3.12
scripts/setup_native.sh --only clm --wheelhouse /path/to/wheelhouse
```

该目录必须包含与目标解释器版本及操作系统平台匹配的兼容 wheel，并完整覆盖所选环境的锁定依赖。脚本会从原封未动的锁文件导出带哈希的依赖清单、创建对应的 `uv` 虚拟环境，并执行 `uv pip sync --require-hashes --no-index --offline`，随后通过 `UV_FIND_LINKS` 指向该目录执行 `uv sync --locked --offline` 复核。该模式下的所有导出与安装步骤均完全离线运行（若本地尚未安装目标 Python 解释器需提前提供），临时导出的依赖文件会在成功或失败退出时自动清理。

整个过程不会改写任何锁文件，也不会把本地 wheel 目录写入项目配置；一旦缺失 wheel 或哈希不匹配，安装立即中止。这两个原生环境子项目不会构建本地自研 Python 包。

## Python 依赖边界

两个环境均支持 Python `>=3.12,<3.14`，同时兼容 CLM 行动体的 Python 版本范围与主项目的最低版本要求。每个环境各自拥有独立的 `pyproject.toml` 与完整带哈希的 `uv.lock`（基于公共 PyPI 源），绝不在同一虚拟环境中混装不同版本的 Harbor。两个环境均同步锁定了 LiteLLM、OpenAI、PyYAML 与 tiktoken。注意：`clm` SDK 环境仅安装锁定的运行依赖，并不直接安装 CLM 行动体包本身（该独立包及其入口定义见 `benchmarks/baselines/clm/pyproject.toml`，默认 tiktoken 路径无需安装可选的 Hugging Face 分词器额外依赖）。

`e2b` 额外依赖组安装了 Harbor E2B 传输层所需的 E2B SDK 与 Dockerfile 解析器；`native` 环境还额外安装了 `mini-swe-agent` 以提供本地行动体与模型封装模块。两个环境均不安装 PyTorch、模型推理引擎或模型权重，导入 `minisweagent.models` 无需 GPU 运行时。仅靠主项目的开发虚拟环境无法替代这两个独立的原生行动体环境。

## 配置启动解释器路径

安装脚本完成后会打印绝对路径形式的 `NATIVE_PYTHON` 与 `CLM_PYTHON`。请在实验启动配置或启动 Self-Context 的 shell 中显式设置这两个变量：

```sh
# Run from the release root.
export NATIVE_PYTHON="$PWD/benchmarks/configs/environments/native/.venv/bin/python"
export CLM_PYTHON="$PWD/benchmarks/configs/environments/clm/.venv/bin/python"
```

请保留 `.venv/bin/python` 路径本身，切勿将其符号链接解析（realpath）到底层系统 Python 可执行文件，否则会丢失虚拟环境的隔离包路径。原生评测启动器会自动为 Harbor 0.20.0 行动体选用 `NATIVE_PYTHON`，为 CLM 选用 `CLM_PYTHON`，并自动注入评测运行框架与行动体源码路径。若手动直接调用模块，请显式传入 `PYTHONPATH`：

```sh
PYTHONPATH="$PWD:$PWD/src" "$NATIVE_PYTHON" -c \
  'from harnesses.native.agentenv import AgentEnvEnvironment'
PYTHONPATH="$PWD:$PWD/src" "$CLM_PYTHON" -c \
  'from harnesses.native.agentenv16 import ClmAgentEnv'
```

上述导入校验无需 AgentENV 令牌，也不会创建远程沙箱。若直接导入 CLM 行动体类，还需按[基线方法](baselines.md)说明将拉取的 CLM 源码目录一并加入 `PYTHONPATH`。

## 另行准备原生基准资产

安装 Python 依赖包不会自动拉取基准测试任务、行动体源码树、离线运行时包、Spell 编译包或沙箱模板。请参照[原生已安装智能体启动](native-launch.md)与 [AgentENV 配置](agentenv.md)准备对应 Harbor 版本的资源配置档案（资源配置档案描述任务资产与归属关系，而本页的 `uv` 子项目仅管理 Python 解释器依赖）。

正式启动实验前，请配置好对应的资源档案路径、显式的 AgentENV 连接参数与 `owner`，以及模型与裁判服务端点。CLM 的 BrowseComp-Plus Docker 路径则结合 `CLM_PYTHON` 解释器与 [BrowseComp-Plus CLM](bcp-clm.md) 中说明的宿主机 Docker 配置运行。安装上述虚拟环境不会自动启动 Docker、AgentENV、模型服务、检索服务或裁判服务。

## 源码与 CI 冒烟自检

在发布根目录下校验两个虚拟环境的依赖一致性：

```sh
for profile in native clm; do
  uv pip check --python "benchmarks/configs/environments/$profile/.venv/bin/python"
done
```

按上文设置好 `NATIVE_PYTHON` 与 `CLM_PYTHON` 后，可离线验证源码运行框架与已安装 SDK 类的继承与导入关系（不发起任何远程请求）：

```sh
PYTHONPATH="$PWD:$PWD/src" "$NATIVE_PYTHON" - <<'PY'
import minisweagent.models
from harbor.environments.base import BaseEnvironment
from harbor.environments.e2b import E2BEnvironment
from harbor.environments.capabilities import EnvironmentResourceCapabilities
from harnesses.native.agentenv import AgentEnvEnvironment
from self_context.resources import resource_root

assert issubclass(AgentEnvEnvironment, E2BEnvironment)
assert issubclass(AgentEnvEnvironment, BaseEnvironment)
assert EnvironmentResourceCapabilities(cpu_request=True).cpu_request
assert resource_root().is_dir()
PY
PYTHONPATH="$PWD:$PWD/src" "$CLM_PYTHON" - <<'PY'
from e2b import AsyncSandbox, Sandbox
from harbor.environments.e2b import E2BEnvironment
from harnesses.native.agentenv16 import ClmAgentEnv

assert issubclass(ClmAgentEnv, E2BEnvironment)
assert callable(AsyncSandbox.create)
assert callable(Sandbox.create)
PY
```

## 查看或更新依赖锁文件

离线查看两个环境中已安装的 SDK 版本号：

```sh
for profile in native clm; do
  "benchmarks/configs/environments/$profile/.venv/bin/python" -c \
    'from importlib.metadata import version; print({p: version(p) for p in ("harbor", "e2b", "litellm", "openai")})'
done
```

若在不改动依赖的前提下重装环境，直接重新执行安装脚本即可；若需主动升级或调整某个环境的依赖，请仅编辑对应子项目的 `pyproject.toml`，重新生成该子项目的锁文件并重装：

```sh
uv lock --project benchmarks/configs/environments/native --python 3.12
scripts/setup_native.sh --only native
```

正式启动评测作业前请仔细审阅锁文件变更并回归测试对应的行动体导入与传输接口；分发更新后的环境配置时需同时提交 `pyproject.toml` 与 `uv.lock`。
