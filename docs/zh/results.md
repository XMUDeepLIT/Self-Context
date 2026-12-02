# 结果汇总与聚合

[English](../results.md) | **简体中文**

若需查阅论文手稿汇报的各基准得分、完整对比表格及相对于 `Vanilla Harness`（原生基线）的性能增益，请参阅[论文汇报结果](paper-results.md)。本指南说明如何聚合全新运行的实验结果，以及如何解读实验完成度与用量统计。

## 重复实验种子（Repetitions）

对每组“基座模型 × 评测基准 × 对比方法”分别使用随机种子 0、1、2 独立运行三次。随机种子唯一标识单次重复运行，并在客户端支持时作为采样随机种子透传（BrowseComp-Plus 的常规行动体采用贪心解码）。落盘记录中同时保存重复实验编号与实际发出的请求参数。

## 评分口径

| 评测基准 | 得分计算方式 |
| --- | --- |
| BrowseComp-Plus | 使用 Qwen3.8-27B 独立裁判模型判分；标准答案对行动体全程不可见 |
| Terminal-Bench 2.1 | 可执行验证器产出的二值奖励（0 或 1） |
| QwenClawBench v1.1 | 原生细粒度部分得分（取值范围 `[0, 1]`） |

聚合时直接保留 QwenClawBench 的连续部分得分，切勿做二值化截断。任务失败计为 `0` 分；缺失验证器结果视为数据缺失（missing data），而非按 `0` 分计入均值。行动模型与裁判模型的 token 用量分开统计；若存在未知用量则标记为 `null`，并单独汇报已观测到的局部累计值。

运行完成度包含三个相互正交的维度：

- **评分完成度（Grade completion）：** 所有目标任务是否均产出了合法的验证器评分记录。
- **行动体退出状态（Actor exit）：** 行动体进程是否正常退出。
- **录制完成度（Recording completion）：** 必需的轨迹与报文产物是否完整落盘。

即使行动体在产出结果后异常退出或因触及调用预算而停止，已生成的有效验证器评分依然予以保留。基础设施故障与任务本身求解失败在状态字段中严格区分。

## 多轮结果聚合

聚合命令读取每个运行目录下的 `run.json` 与 `grades.json`。`grades.json` 是由任务 ID、得分与评分来源标签组成的记录列表（自动生成的记录还包含源产物路径与哈希）。QwenClawBench 的最小评分记录示例如下：

```json
[{"task_id": "example-id", "score": 0.5, "grade_source": "native verifier"}]
```

```sh
self-context aggregate outputs/qwen38/bcp/self-context/seed-0 \
  outputs/qwen38/bcp/self-context/seed-1 \
  outputs/qwen38/bcp/self-context/seed-2
```

聚合输出会列出每次重复运行的得分，以及三次运行的均值与样本标准差。若检测到重复任务 ID、非法分值、缺失评分来源、任务集合不完整或受限题数的冒烟运行，聚合器均会直接报错拒绝；请仅传入完整的全量基准评测目录。
