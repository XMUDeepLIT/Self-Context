# Self-Context：面向长程智能体的图结构上下文自管理框架

[![arXiv](https://img.shields.io/badge/arXiv-2612.01681-b31b1b)](https://arxiv.org/abs/2612.01681) [![HF Paper](https://img.shields.io/badge/Hugging%20Face-Paper-fcd022?logo=huggingface&logoColor=000)](https://huggingface.co/papers/2612.01681) [![Project Page](https://img.shields.io/badge/project-self--context.github.io-15785c)](https://self-context.github.io/) [![CI](https://github.com/XMUDeepLIT/Self-Context/actions/workflows/ci.yml/badge.svg)](https://github.com/XMUDeepLIT/Self-Context/actions/workflows/ci.yml) [![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](pyproject.toml) [![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[English](README.md) | **简体中文**

**让调用工具的大语言模型自主决定记住什么、折叠什么、展开什么。** Self-Context 是部署在冻结大语言模型（LLM）与其原生运行框架（harness）之间的图结构即插即用上下文自管理框架，通过结合**历史管理** $\mathcal{T}$ 与**图管理** $\mathcal{G}$，无需重训模型权重或改动任务工具即可实现长程上下文自管理。

[论文](https://arxiv.org/abs/2612.01681) · [HF Paper](https://huggingface.co/papers/2612.01681) · [项目主页](https://self-context.github.io/) · [快速开始](#快速开始) · [工作原理](#工作原理) · [实验结果](#实验结果) · [接入自定义智能体](#接入自定义智能体) · [复现论文实验](#复现论文实验) · [代码结构导览](#代码结构导览) · [致谢与归属](#致谢与第三方归属说明) · [完整文档](docs/zh/README.md)

[![Self-Context 核心导览短片：两难困境、自管理机制与实测表现](https://self-context.github.io/static/media/showcase_zh.gif)](https://self-context.github.io/static/media/showcase_zh.mp4)

## 快速开始

在已安装 Git、Python 3.12 与 [uv](https://docs.astral.sh/uv/getting-started/installation/) 的 Linux/POSIX 环境中运行：

```sh
git clone https://github.com/XMUDeepLIT/Self-Context.git
cd Self-Context
uv sync --locked
uv run --no-sync python quick_start.py
```

该演示完全离线运行，**无需 API 密钥、模型权重、数据集或沙箱环境**，通过预设响应直接驱动真实的工作图与整轮折叠引擎。

实际输出节选：

```text
Fold turn 1: 12384 -> 5273 serialized context characters (exact character count; not model tokens)
Answer: The River Alder runs through Larkspur, Mira Vale's birthplace.
```

## 工作原理

长程智能体面临两大核心上下文瓶颈：直接累积历史（`Vanilla Harness`，原生基线）带来的**累积上下文噪声**（accumulating context noise），以及外部摘要器覆盖后续轮次仍需回看的原始线索所导致的**不可逆上下文压缩**（irreversible context compaction）。Self-Context 将上下文整理权直接交给行动模型本身，通过结合历史管理 $\mathcal{T}$ 与图管理 $\mathcal{G}$，无需重训模型权重或改动任务工具即可在每一轮组装下一轮面向模型的上下文 $c_t = F_t \oplus G_t$：

```text
  Agent Harness (OpenAI / Anthropic SDK, unchanged tools & verifiers)
        │  native history H_t
        ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  Self-Context Gateway  (c_t = F_t ⊕ G_t)                        │
  │   • Graph Management 𝒢   : <node op="add|edit|link|remove" .../>│
  │   • History Management 𝒯 : <node op="fold|unfold" turns="k"/>   │
  └─────────────────────────────────────────────────────────────────┘
        │  next context c_t                  ▲  <graph> ops + action
        ▼                                    │
  Upstream LLM (vLLM / SGLang / OpenAI / Anthropic)
```

- **可编辑工作图** ($`G_t = \mathcal{G}(G_{t-1}, u_t^{\mathcal{G}})`$)：通过 `add`、`edit`、`link` 与 `remove` 维护 `goal`、`subgoal`、`finding`、`hypothesis`、`plan` 与 `answer` 节点（在记录的 255,208 次操作中，删除与新增之比达 `0.88×`）。
- **关键历史** ($`F_t = \mathcal{T}(H_t, U_t)`$)：支持整轮可逆折叠（`fold`）与按需无损展开（`unfold`），将完整交互轮次 $(h_i, a_i, o_i)$——包括助手文本、保留的推理内容、工具调用及配对的工具返回结果——折叠为简短的助手摘要说明，同时完整保留原生历史 $H_t$，以便 `unfold` 按需无损恢复任意原始轮次。

原生运行框架照常执行任务工具；网关在向外返回响应前剥离 `<graph>` 块，并在构造下一轮输入前更新 $F_t$ 与 $G_t$。

![论文图 2：模型、网关、工作图与原生运行框架](docs/paper/method.png)

[历史管理协议](docs/zh/whole-turn-fold.md) · [系统架构](docs/zh/architecture.md) · [为什么需要上下文自管理（论文图 1）](docs/paper/intro.png)

## 实验结果

在 **BrowseComp-Plus**（搜索）、**Terminal-Bench 2.1**（代码）与 **QwenClawBench v1.1**（工作流）三次独立运行评测中，Self-Context 在两个基座模型上均取得了全部 9 种评测方法中的最高宏平均分，并在全部 6 组“模型—基准”组合上全面超越 `Vanilla Harness`。表中增益为相对于 `Vanilla Harness` 的百分点（pp）提升。

| 基座模型 | Vanilla Harness | Self-Context | 增益 |
|---|---:|---:|---:|
| Qwen3.6-27B | 47.8% | **51.4%** | **+3.6 pp** |
| Qwen3.8-27B | 64.1% | **69.8%** | **+5.7 pp** |

在 Qwen3.8-27B 上，BrowseComp-Plus 从 **53.1% 提升至 57.3%**，Terminal-Bench 2.1 从 **74.2% 提升至 82.0%**，QwenClawBench v1.1 从 **65.0% 提升至 70.2%**；与此同时，Terminal-Bench 2.1 与 QwenClawBench v1.1 的交互轮数分别**减少 31.8%** 与 **25.1%**。

<details>
<summary>论文结果表格与累计成功率曲线</summary>

![论文表 1：9 种方法在两个基座模型上的评测结果](docs/paper/main_results.png)

![论文表 2：Qwen3.8-27B 上的组件消融结果](docs/paper/ablations.png)

![Qwen3.8-27B 上随智能体交互轮次变化的累计成功率/得分曲线](docs/paper/cumulative_success.png)

</details>

[完整实验结果、指标与源数据](docs/zh/paper-results.md) · [论文图表导出溯源](docs/zh/paper/README.md)

## 接入自定义智能体

保留原有的智能体与工具定义，仅将 SDK 的 `base_url` 指向 Self-Context 网关。对于 OpenAI 兼容上游服务，请先下载对应的本地[行动模型分词器](docs/zh/models.md)，随后启动网关：

```sh
uv run --no-sync self-context-gateway \
  --upstream http://127.0.0.1:8000/v1 --model Qwen3.8-27B \
  --provider openai --tokenizer /path/to/Qwen3.8-27B-FP8 \
  --port 8700 --log-dir outputs/gateway-openai
```

将 OpenAI 客户端的 `base_url` 设为 `http://127.0.0.1:8700/v1`，或将 Anthropic 客户端的 `base_url` 设为 `http://127.0.0.1:8700`。两种客户端格式均可搭配任一上游提供商使用。你也可以在 Python 进程内直接嵌入工作图或 ASGI 网关：

```python
from self_context import GatewayConfig, Graph, create_app, serialize_graph

# 1. Inspect or drive the working graph directly
graph = Graph()
graph.add("g", "Find Mira Vale's birthplace river", turn=0, type="goal")
graph.add("f1", "Born in Larkspur (River Alder)", turn=1, type="finding", parents=["g"])
print(serialize_graph(graph))

# 2. Or mount the ASGI gateway in-process with explicit settings
app = create_app(
    GatewayConfig(
        provider="openai",
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen3.8-27B",
        default_mode="self_context",
    )
)
```

关于 Anthropic 上游配置、网关与提供商独立凭据、报文录制以及会话断点恢复，请参阅[网关指南](docs/zh/gateway.md)。

## 复现论文实验

| 维度 | 评测范围 |
|---|---|
| 基座模型 | Qwen3.6-27B-FP8 (`qwen36`)、Qwen3.8-27B-FP8 (`qwen38`) |
| 评测基准 | BrowseComp-Plus (`bcp`，830 个搜索任务)、Terminal-Bench 2.1 (`tb21`，89 个代码任务)、QwenClawBench v1.1 (`qwenclaw`，100 个工作流任务) |
| 对比方法 | Self-Context、Vanilla Harness、Mem1、Spell、SLA、Self-Compact、Context-Folding、CLM、ACM |
| 组件消融 | `w/o` $\mathcal{T}$（`graph-only`，不含历史管理）、`w/o` $\mathcal{G}$（`fold-only`，不含图管理）、`w/o` $\mathcal{T}$ `and` $\mathcal{G}$（`flat-xml`，不含 $\mathcal{T}$ 与 $\mathcal{G}$） |

请先准备[模型](docs/zh/models.md)、[数据集](docs/zh/datasets.md)、[基线方法](docs/zh/baselines.md)与[执行环境](docs/zh/execution-environments.md)。Terminal-Bench 2.1 与 QwenClawBench v1.1 默认使用 AgentENV；设置 `NATIVE_BACKEND=docker` 可在这些基准上为 Self-Context 选择宿主机 Docker 后端。请妥善保管私有凭据（参见 [.env.example](.env.example)），且从已安装的 wheel 运行时请保持 `SELF_CONTEXT_ROOT` 未设置（unset）。

```sh
uv sync --locked --extra data --group dev
uv run --no-sync self-context doctor
uv run --no-sync self-context run --model qwen38 --benchmark bcp \
  --method self-context --seed 0 --limit 1 --dry-run
```

单任务冒烟检查、完整 3 随机种子实验矩阵及结果聚合请参阅[实验运行指南](docs/zh/running.md)；底层报文录制与轨迹校验请参阅[轨迹与日志](docs/zh/trajectories.md)。

## 代码结构导览

| 目录路径 | 核心内容 |
|---|---|
| [`src/self_context/`](src/self_context/) | CLI、网关、协议编解码器、模型后端以及 [`engine/`](src/self_context/engine/) 图与历史管理运行时 |
| [`benchmarks/`](benchmarks/README_zh.md) | 评测运行框架 [`harnesses/`](benchmarks/harnesses/)、对比基线 [`baselines/`](benchmarks/baselines/)、配置文件 [`configs/`](benchmarks/configs/README_zh.md) 及 [`vendor/bcp/`](benchmarks/vendor/bcp/) 检索组件 |
| [`scripts/`](scripts/README_zh.md) | 环境初始化、数据集/模型准备、任务启动与发布校验脚本 |
| [`docs/`](docs/zh/README.md) | 系统架构、协议规范、复现指南与论文结果快照（中文文档位于 [`docs/zh/`](docs/zh/README.md)） |
| [`tests/`](tests/) | 离线单元测试、网关与协议测试、发布合规性回归测试 |

建议先阅读[文档目录](docs/zh/README.md)与[系统架构](docs/zh/architecture.md)；修改核心引擎前请参阅[贡献指南](CONTRIBUTING_zh.md)与[测试与验证](docs/zh/validation.md)。

## 致谢与第三方归属说明

本项目的评测基础设施与对比基线构建于开源基准测试、智能体运行框架及上下文管理实现之上。所有适配或内置的第三方组件均完整保留其上游版权声明、锁定提交版本与许可证：

| 类别 | 项目 / 论文 | 上游仓库与锁定版本 | 许可证 | 本地路径 |
|---|---|---|---|---|
| **Agent Harness** | Harbor | [laude-institute/harbor](https://github.com/laude-institute/harbor) (`v0.20.0`, `v0.16.1`) | Apache-2.0 | [`benchmarks/harnesses/native/`](benchmarks/harnesses/native/) |
| **Agent Harness** | mini-SWE-agent | [SWE-agent/mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) (`v2.4.6`) | MIT | [`benchmarks/harnesses/native/`](benchmarks/harnesses/native/) |
| **Benchmark** | BrowseComp-Plus | [texttron/BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus) (Chen et al., 2025) | MIT (dataset card) | [`benchmarks/vendor/bcp/`](benchmarks/vendor/bcp/) |
| **Benchmark** | Terminal-Bench 2.1 | [laude-institute/terminal-bench](https://github.com/laude-institute/terminal-bench) (`2.1`) | Apache-2.0 | [`benchmarks/harnesses/native/`](benchmarks/harnesses/native/) |
| **Benchmark** | QwenClawBench v1.1 | [SKYLENAGE-AI/QwenClawBench](https://github.com/SKYLENAGE-AI/QwenClawBench) (`ca8af7f9`) | MIT | [`benchmarks/harnesses/qwenclawbench/`](benchmarks/harnesses/qwenclawbench/) |
| **Baseline** | SLA | [Alex-q-z/stateless-language-agents](https://github.com/Alex-q-z/stateless-language-agents) (`1271183f`) | 论文参考实现 | [`benchmarks/baselines/sla/`](benchmarks/baselines/sla/) |
| **Baseline** | CLM | [facebookresearch/context-language-models](https://github.com/facebookresearch/context-language-models) (`648a48b2`) | CC BY-NC 4.0 | [`benchmarks/baselines/clm/`](benchmarks/baselines/clm/) |
| **Baseline** | Spell | [lukejoconnor/spell](https://github.com/lukejoconnor/spell) (`29cc9201`) | MIT | [`benchmarks/baselines/spell/`](benchmarks/baselines/spell/) |
| **Baseline** | ACM | [lixiaochuan2020/agentic-context-management](https://github.com/lixiaochuan2020/agentic-context-management) (`f06f90e7`) | MIT | [`benchmarks/baselines/acm/`](benchmarks/baselines/acm/) |
| **Baseline** | Context-Folding | [sunnweiwei/FoldAgent](https://github.com/sunnweiwei/FoldAgent) (`58a2d696`) | Apache-2.0 | [`benchmarks/baselines/folding/`](benchmarks/baselines/folding/) |
| **Baseline** | Self-Compact | [tianjianl/selfcompact](https://github.com/tianjianl/selfcompact) (`12958172`) | MIT | [`benchmarks/baselines/selfcompact/`](benchmarks/baselines/selfcompact/) |
| **Baseline** | Mem1 | [MIT-MI/MEM1](https://github.com/MIT-MI/MEM1) (`7571dcca`) | MIT | [`benchmarks/baselines/mem1/`](benchmarks/baselines/mem1/) |
| **Style Config** | Google Python Style | [google/styleguide](https://github.com/google/styleguide) (`pylintrc`) | Apache-2.0 | [`.pylintrc`](.pylintrc) |

完整的文件级 SHA-256 溯源清单与许可证文本详见 [`NOTICE`](NOTICE)、[`benchmarks/harnesses/NOTICE.md`](benchmarks/harnesses/NOTICE.md)、[`benchmarks/vendor/bcp/NOTICE.md`](benchmarks/vendor/bcp/NOTICE.md) 以及 [`benchmarks/configs/provenance/`](benchmarks/configs/provenance/)。

## 引用

```bibtex
@misc{wang2026self-context,
  title         = {Self-Context: Graph-Based Context Self-Management for Long-Horizon Agents},
  author        = {Ziheng Wang and Chengyi Yang and Renxu Bao and Zhishang Xiang and Chengsong Huang and Wenhao Li and Junnan Zhu and Delai Qiu and Yining Wang and Shengping Liu and Jinsong Su},
  year          = {2026},
  eprint        = {2612.01681},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.01681}
}
```

## 许可证

Self-Context 自研代码采用 [Apache-2.0](LICENSE) 许可证发布。内置第三方组件保留其各自的原始许可证；例如 CLM 采用 CC BY-NC 4.0。详见 [NOTICE](NOTICE) 与[基线源码说明](docs/zh/baselines.md)。
