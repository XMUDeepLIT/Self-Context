# 论文图表与结果快照

[English](../../paper/README.md) | **简体中文**

本目录对应的文件复现自 Self-Context 论文手稿提交版本
`087f541f5357ea3e14307b498537be0e2a18f2ee`。

| 文件 | 论文手稿来源 |
|---|---|
| [intro.png](../../paper/intro.png) | 图 1，`figure/intro.pdf` |
| [method.png](../../paper/method.png) | 图 2，`figure/method.pdf` |
| [main_results.png](../../paper/main_results.png) | 表 1，由[原始 LaTeX 源码](../../paper/source_main_results.tex)编译渲染 |
| [ablations.png](../../paper/ablations.png) | 表 2，由[原始 LaTeX 源码](../../paper/source_ablation_study.tex)编译渲染 |
| [cumulative_success.png](../../paper/cumulative_success.png) | 附录累计成功率曲线图，`figure/analyse_cumulative_success.pdf` |

所有图片均由论文 PDF 直接以 288 dpi 导出为 PNG；表格图像直接裁剪自编译后的手稿 PDF（含原表题）。未做任何重绘、改色或重标注，亦未修改论文仓库。

[provenance.json](../../paper/provenance.json) 记录了源文件哈希、导出图像哈希、渲染缩放比例与表格裁剪坐标。[results.json](../../paper/results.json) 完整转录了两份 LaTeX 快照中的 18 行主实验结果与 4 行组件消融结果，并记录了根据表中均值计算的相对于 `Vanilla Harness`（原生基线）的增益。

表中得分为百分比（%），得分增益为百分点（percentage points，pp）；交互轮数降幅为基于汇报轮数均值计算的相对百分比，不代表 token 消耗、端到端延迟或总推理成本。基准评测完成度判定与聚合规则详见[结果汇总与聚合指南](../results.md)。
