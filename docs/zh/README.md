# 文档目录

[English](../README.md) | **简体中文**

建议先阅读根目录 [README](../../README_zh.md) 了解离线快速体验与网关接入方式，再按需查阅以下专题指南。

## 快速上手与网关

- [安装指南](installation.md)：Python 3.12、`uv`、wheel 分发包安装与隔离的基线运行环境。
- [网关指南](gateway.md)：配合 OpenAI 与 Anthropic SDK 运行 `self-context-gateway`、凭据隔离、报文录制与会话断点恢复。
- [消息协议](protocols.md)：请求/响应编解码器与跨提供商协议转换规则。
- [上下文窗口](context-windows.md)：窗口计数、预留余量与超限保护策略。

## 核心引擎与系统架构

- [系统架构](architecture.md)：协议编解码器、模型后端、工作图 $G_t$ 与历史管理 $\mathcal{T}$ 的分层设计。
- [整轮折叠与展开（历史管理）](whole-turn-fold.md)：交互轮次 $(h_t, a_t, o_t)$ 整轮可逆折叠（`fold`）与按需无损展开（`unfold`）的协议与运行时语义。
- [共享实现与模块边界](code-structure.md)：`self_context`、`harnesses` 与 `baselines` 之间的规范模块职责归属。
- [扩展方向](extensions.md)：添加自定义上下文配置方案、运行框架或上游模型提供商。

## 评测基准与执行环境

- [数据集与辅助分词器](datasets.md)：数据集准备与辅助分词器目录结构。
- [模型检查点与推理服务](models.md)：基座模型检查点（`Qwen3.6-27B-FP8`、`Qwen3.8-27B-FP8`）、裁判模型与本地分词器。
- [BrowseComp-Plus](browsecomp-plus.md)：搜索基准准备、BM25 语料检索服务与评测流程。
- [Terminal-Bench 2.1](terminal-bench.md)：代码基准准备、Harbor 行动体配置与任务验证器。
- [QwenClawBench](qwenclawbench.md)：工作流基准准备、OpenClaw 运行器及量表/自动评分。
- [执行环境](execution-environments.md)：在 AgentENV、DinD 与显式宿主机 Docker（`NATIVE_BACKEND=docker`）之间选择执行后端。
- [AgentENV 配置](agentenv.md)：面向 Terminal-Bench 与 QwenClawBench 的远程沙箱准备与校验。
- [原生运行环境](native-environments.md)：隔离的 Harbor SDK 虚拟环境配置。
- [原生已安装智能体启动](native-launch.md)：任务准备、端口转发与沙箱生命周期管理。

## 对比基线与组件消融

- [基线方法](baselines.md)：`Vanilla Harness`、`Mem1`、`Self-Compact`、`Context-Folding`、`ACM`、`CLM`、`SLA` 与 `Spell` 的环境准备与适配器说明。
- [BrowseComp-Plus CLM](bcp-clm.md)：CLM 在 BrowseComp-Plus 上的分阶段检索技能挂载与预算门控。
- [Spell 录制与取消机制](spell-retention.md)：Spell 的 JVM 响应同步、EDN 事件日志与取消清理流程。
- [组件消融](ablations.md)：用于 `w/o` $\mathcal{T}$ （`graph-only`）、`w/o` $\mathcal{G}$ （`fold-only`）与 `w/o` $\mathcal{T}$ `and` $\mathcal{G}$ （`flat-xml`）的 `ContextProfile` 开关。

## 论文复现、实验结果与测试验证

- [实验运行指南](running.md)：空跑预检（dry-run）、冒烟测试与完整 3 随机种子评测矩阵。
- [结果汇总与聚合](results.md)：评分核验与多轮运行得分/交互轮数聚合规则。
- [论文汇报结果](paper-results.md)：论文正文汇报的汇总表格与核心指标。
- [论文图表与结果快照](paper/README.md)：高分辨率论文图表导出、原始 LaTeX 表格快照及 [`results.json`](../paper/results.json)。
- [轨迹与日志](trajectories.md)：底层传输记录、逐轮轨迹与运行后录制完整性校验。
- [测试与验证](validation.md)：代码格式化、静态检查、发布合规扫描、wheel 验证及可选的 GPU 可移植性探针。
