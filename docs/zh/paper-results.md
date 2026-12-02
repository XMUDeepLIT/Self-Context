# 论文汇报结果

[English](../paper-results.md) | **简体中文**

本页汇总论文 [arXiv:2612.01681](https://arxiv.org/abs/2612.01681) 在 **Qwen3.6-27B** 与 **Qwen3.8-27B** 两个基座模型上跨 **BrowseComp-Plus**（830 个搜索任务）、**Terminal-Bench 2.1**（89 个代码任务）与 **QwenClawBench v1.1**（100 个工作流任务）汇报的评测结果。

## 主实验对比

表中得分为三次独立运行的均值百分比（%）；括号内数值为同基座模型下相对于 `Vanilla Harness`（原生基线）提升的百分点（percentage points，pp）。

| 基座模型 | 方法 | 搜索：BrowseComp-Plus | 代码：Terminal-Bench 2.1 | 工作流：QwenClawBench v1.1 | 宏平均（Macro Avg.） |
|---|---|---:|---:|---:|---:|
| Qwen3.6-27B | Vanilla Harness | 41.6 | 49.4 | 52.3 | 47.8 |
| Qwen3.6-27B | Self-Context (Ours) | **47.3 (+5.7)** | **53.6 (+4.2)** | **53.2 (+0.9)** | **51.4 (+3.6)** |
| Qwen3.8-27B | Vanilla Harness | 53.1 | 74.2 | 65.0 | 64.1 |
| Qwen3.8-27B | Self-Context (Ours) | **57.3 (+4.2)** | **82.0 (+7.8)** | **70.2 (+5.2)** | **69.8 (+5.7)** |

在全部 9 种评测方法（`Vanilla Harness`、`Mem1`、`Spell`、`SLA`、`Self-Compact`、`Context-Folding`、`CLM`、`ACM` 与 `Self-Context`）中，`Self-Context` 在两个基座模型上均取得了最高宏平均分。

![论文表 1](../paper/main_results.png)

宏平均分为三个基准测试得分的无加权算术平均值。

## 交互轮数对比

| 基座模型 | 评测基准 | Vanilla Harness | Self-Context | 相对降幅 |
|---|---|---:|---:|---:|
| Qwen3.6-27B | Terminal-Bench 2.1 | 49.4 | 40.1 | 18.8% |
| Qwen3.6-27B | QwenClawBench v1.1 | 11.7 | 9.6 | 17.9% |
| Qwen3.8-27B | Terminal-Bench 2.1 | 49.3 | 33.6 | 31.8% |
| Qwen3.8-27B | QwenClawBench v1.1 | 17.1 | 12.8 | 25.1% |

相对降幅按表 1 轮数均值由 `(Vanilla 轮数 - Self-Context 轮数) / Vanilla 轮数` 计算得出。在 BrowseComp-Plus 上，`Self-Context` 的平均交互轮数略高于 `Vanilla Harness`（Qwen3.6-27B 上为 17.5 vs. 15.9，Qwen3.8-27B 上为 15.4 vs. 14.5），因为模型会持续交叉核验多跳检索假设，而非过早终止作答。

## 组件消融实验

在 Qwen3.8-27B 上（论文表 2），完整 `Self-Context` 取得 **69.8%** 宏平均分：
- `w/o` $\mathcal{T}$（不含历史管理，`graph-only`）：**64.0%**
- `w/o` $\mathcal{G}$（不含图管理，`fold-only`）：**61.2%**
- `w/o` $\mathcal{T}$ `and` $\mathcal{G}$（不含 $\mathcal{T}$ 与 $\mathcal{G}$，仅保留 XML `<commit>`，`flat-xml`）：**57.6%**

![论文表 2](../paper/ablations.png)

## 随交互轮次变化的累计成功率

论文绘制了 Qwen3.8-27B 上全部 9 种方法随智能体交互轮数增长的累计成功率/得分曲线：

![论文累计成功率曲线](../paper/cumulative_success.png)

## 源数据与复现链接

- [结构化数值快照](../paper/results.json)：包含全部主实验与组件消融行数据。
- [主实验原始 LaTeX 表格](../paper/source_main_results.tex)。
- [组件消融原始 LaTeX 表格](../paper/source_ablation_study.tex)。
- [图像导出溯源清单](../paper/provenance.json)：手稿提交哈希与图像 SHA-256。
- [论文图表导出说明](paper/README.md)。
- [全量评测结果聚合规则](results.md)。
- [模型、数据与实验运行指南](running.md)。

所有图表均直接导出自论文手稿 PDF，未针对图像展示修改源码仓库或评测逻辑。
