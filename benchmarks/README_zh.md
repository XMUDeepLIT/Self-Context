# 评测基准与基线方法

[English](README.md) | **简体中文**

本目录集中存放所有评测基准适配器、对比基线实现、配置清单及内置任务辅助工具：

- [`harnesses/`](harnesses/)：面向 **BrowseComp-Plus**（搜索）、**Terminal-Bench 2.1**（代码）与 **QwenClawBench v1.1**（工作流）的原生评测适配器与沙箱传输层（`native/`、`qwenclawbench/`、`bcp_clm.py`）。
- [`baselines/`](baselines/)：对比上下文管理方法（**SLA**、**CLM**、**Spell**、**ACM**、**Context-Folding**、**Self-Compact**、**Mem1**）及共享策略桥接层。
- [`configs/`](configs/README_zh.md)：模型检查点配置、辅助分词器、隔离的原生 SDK 环境锁文件（`environments/`）以及 SHA-256 溯源清单（`provenance/`）。
- [`vendor/`](vendor/)：内置的 BrowseComp-Plus BM25 检索与文档存储辅助模块。

> **导入兼容性：** 已安装的 wheel 与源码检出均通过 [`src/harnesses/`](../src/harnesses/__init__.py) 与 [`src/baselines/`](../src/baselines/__init__.py) 中的轻量命名空间垫片导出 `harnesses.*` 与 `baselines.*`，在保持仓库根目录整洁的同时无需改动 Harbor 智能体入口路径。

## 上游代码归属与许可证

`benchmarks/` 下的所有第三方评测适配器、任务评分器及基线实现均锁定至上游指定版本，并保留原始许可证：

| 组件 | 上游仓库 | 锁定版本 / 提交 | 许可证 | 声明 / 许可证文件 |
|---|---|---|---|---|
| **Harbor** | [laude-institute/harbor](https://github.com/laude-institute/harbor) | `v0.20.0` / `v0.16.1` | Apache-2.0 | [`harnesses/licenses/Harbor-Apache-2.0.txt`](harnesses/licenses/Harbor-Apache-2.0.txt) |
| **mini-SWE-agent** | [SWE-agent/mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) | `v2.4.6` | MIT | [`harnesses/NOTICE.md`](harnesses/NOTICE.md) |
| **QwenClawBench** | [SKYLENAGE-AI/QwenClawBench](https://github.com/SKYLENAGE-AI/QwenClawBench) | `ca8af7f914f76082b4c27c21481da2495a5d5125` | MIT | [`harnesses/licenses/QwenClawBench-MIT.txt`](harnesses/licenses/QwenClawBench-MIT.txt) |
| **BrowseComp-Plus** | [texttron/BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus) | `arXiv:2508.06600` | MIT (dataset card) | [`vendor/bcp/NOTICE.md`](vendor/bcp/NOTICE.md) |
| **SLA** | [Alex-q-z/stateless-language-agents](https://github.com/Alex-q-z/stateless-language-agents) | `1271183f6c73729d0c5e1602e12951fba59cf657` | 论文参考实现 | [`../docs/zh/baselines.md`](../docs/zh/baselines.md) |
| **CLM** | [facebookresearch/context-language-models](https://github.com/facebookresearch/context-language-models) | `648a48b2b2305624b58204288367026823911828` | CC BY-NC 4.0 | [`baselines/clm/LICENSE`](baselines/clm/LICENSE) |
| **Spell** | [lukejoconnor/spell](https://github.com/lukejoconnor/spell) | `29cc920158124747022a6e5bc607c59ffd1e89ff` | MIT | [`baselines/spell/upstream/LICENSE`](baselines/spell/upstream/LICENSE) |
| **ACM** | [lixiaochuan2020/agentic-context-management](https://github.com/lixiaochuan2020/agentic-context-management) | `f06f90e728af8580a4515812425c1620144145a2` | MIT | [`baselines/acm/LICENSE`](baselines/acm/LICENSE) |
| **Context-Folding** | [sunnweiwei/FoldAgent](https://github.com/sunnweiwei/FoldAgent) | `58a2d6964ecebe99940529eace50a0558901b8a5` | Apache-2.0 | [`baselines/folding/upstream/LICENSE`](baselines/folding/upstream/LICENSE) |
| **Self-Compact** | [tianjianl/selfcompact](https://github.com/tianjianl/selfcompact) | `12958172dacb77e71883d189b40638f693cd20de` | MIT | [`baselines/selfcompact/official/selfcompact/LICENSE`](baselines/selfcompact/official/selfcompact/LICENSE) |
| **Mem1** | [MIT-MI/MEM1](https://github.com/MIT-MI/MEM1) | `7571dccad9cbabc95ac7f46de4998e48a5472a19` | MIT | [`baselines/mem1/official/mem1_public/LICENSE`](baselines/mem1/official/mem1_public/LICENSE) |

在仓库根目录运行 `python scripts/vendor_baselines.py --verify`，即可对照 [`configs/provenance/baseline_sources.json`](configs/provenance/baseline_sources.json) 校验所有内置基线快照的 SHA-256 完整性。
