# 组件消融

[English](../ablations.md) | **简体中文**

在 **Qwen3.8-27B** 基座模型上使用随机种子 0、1、2 跨全部三个评测基准对比完整 **Self-Context** 与论文表 2 中的三种组件消融变体。所有变体均通过统一的 `self_context.engine` 与 `ContextProfile` 驱动运行。

| 论文表 2 实验组 | CLI `--method` | 模式 | `ContextProfile` |
|---|---|---|---|
| `Self-Context` ($\mathcal{T} + \mathcal{G}$) | `self-context` | `self_context` | `SELF_CONTEXT` |
| `w/o` $\mathcal{T}$ （不含历史管理） | `graph-only` | `self_context` | `GRAPH_ONLY` |
| `w/o` $\mathcal{G}$ （不含图管理） | `fold-only` | `self_context` | `FOLD_ONLY` |
| `w/o` $\mathcal{T}$ `and` $\mathcal{G}$ （不含 $\mathcal{T}$ 与 $\mathcal{G}$，保留 XML `<commit>` 对照） | `flat-xml` | `flat_xml` | `FLAT_XML` |

- **`w/o`** $\mathcal{T}$ （`graph-only`，不含历史管理）：保留工作图 $G_t$ 操作（`add`、`edit`、`link`、`remove`），禁用 `fold` / `unfold` 执行，并移除历史管理相关的提示词规则。
- **`w/o`** $\mathcal{G}$ （`fold-only`，不含图管理）：保留整轮可逆折叠（`fold`）与按需无损展开（`unfold`），禁用工作图变更操作，且不在 $c_t$ 中拼入序列化的工作图状态。
- **`w/o`** $\mathcal{T}$ **`and`** $\mathcal{G}$ （`flat-xml`，不含 $\mathcal{T}$ 与 $\mathcal{G}$）：同时移除历史管理与图管理两个核心组件，仅保留 XML `<commit>` 结构化包裹对照。

## 运行控制

```sh
for METHOD in self-context graph-only fold-only flat-xml; do
  self-context run --model qwen38 --benchmark bcp --method "$METHOD" --seed 0 --dry-run
done
self-context matrix --kind ablation
python scripts/run_matrix.py --kind ablation --models qwen38 \
  --benchmarks bcp --seeds 0 --limit 1
```

先检查生成的执行计划；移除单条命令中的 `--dry-run` 或为矩阵脚本加上 `--execute` 即可实际启动评测。随后对随机种子 1、2 以及基准 `tb21`、`qwenclaw` 重复执行；正式全量评测时去掉 `--limit`。已完成的完整方法（`self-context`）与 XML 对照（`flat-xml`）运行结果可直接复用，无需重复启动。

若接入自定义运行框架，可通过 `self-context-gateway` 指定 `--method graph-only` 或 `--method fold-only`，详见[网关指南](gateway.md)。启动器会自动构造 `ContextSettings.for_profile(ContextProfile.GRAPH_ONLY)` 或 `ContextSettings.for_profile(ContextProfile.FOLD_ONLY)`。在环境变量边界上，等价配置为 `SELF_CONTEXT_PROFILE=graph_only` 与 `SELF_CONTEXT_PROFILE=fold_only`。`ContextProfile` 会同步控制提示词与执行掩码，切勿仅靠手动删改提示词文本来近似模拟消融实验。

BrowseComp-Plus 的策略窗口为 131072 tokens，Terminal-Bench 2.1 与 QwenClawBench 为 262144 tokens。直连客户端仍需配合相应的[模型窗口门控](context-windows.md)。消融对比期间请保持分词器、上游提供商、任务集合、调用上限与用量统计口径完全一致。
