# 轨迹与日志

[English](../trajectories.md) | **简体中文**

## 核心配置方案

推荐优先通过 `self-context-gateway --method` 或 `self-context run --method` 选择命名的 `ContextProfile`；Python 代码中可使用 `self_context.engine.proxy.settings` 提供的强类型接口 `ContextSettings.for_profile(...)`。配置对象的作用域限定在应用或单次请求级别，不会作为可变全局状态在算法运行期间被篡改。

| 配置项 | 行为说明 |
|---|---|
| `SELF_CONTEXT_PROFILE=self_context` | 启用完整的模型自主图管理 $\mathcal{G}$ 与历史管理 $\mathcal{T}$ 策略。 |
| `SELF_CONTEXT_PROFILE=graph_only` | 仅启用图管理操作（`w/o` $\mathcal{T}$，不含历史管理）。 |
| `SELF_CONTEXT_PROFILE=fold_only` | 仅启用整轮折叠/展开历史管理操作（`w/o` $\mathcal{G}$，不含图管理）。 |
| `SELF_CONTEXT_CHECKPOINTS=1` | 启用 Self-Context 检查点持久化。 |
| `SELF_CONTEXT_BLOCK_REPEATS=1` | 启用重复动作拦截守卫。 |
| `SELF_CONTEXT_BUDGET=0` | 禁用固定预算的工作图/历史硬截断。 |

完整网关策略使用 `SELF_CONTEXT_MODE=self_context`。各 `ContextProfile` 的默认值已对齐正式发布行为；细粒度底层语义开关仅用于受控对比实验，日常接入无需手动设置。消融详情见[组件消融](ablations.md)。

## 落盘记录类型

每次独立运行请分配互不冲突的录制路径：

| 记录类型 | 配置环境变量 | 记录内容 |
|---|---|---|
| 逐轮摘要 | `SELF_CONTEXT_TRACE` | 会话匹配状态、图与历史操作计数、token 用量汇总、截断文本预览 |
| 完整轨迹 | `SELF_CONTEXT_TRACE_FULL` | 入站增量消息、上游请求体与响应体、返回给客户端的动作、工作图状态 $G_t$、已折叠轮次 ID 集合 |
| 底层传输报文 | `SELF_CONTEXT_AUDIT_DIR` | 客户端请求/响应与上游提供商 HTTP 物理尝试记录（含失败与重试） |

`SELF_CONTEXT_TRACE_FULL` 接收 `.jsonl.gz` 压缩文件路径。当客户端运行框架会主动改写早期对话历史时，建议同时单独开启 `SELF_CONTEXT_AUDIT_DIR` 以完整保留每次入站原始请求。请将运行框架侧产物与网关日志一并留存，包括行动体对话记录、工具标准输出、验证器 `stdout`/`stderr`、奖励分值、进程退出码与失败原因（运行框架在最后一次模型响应之后执行的工具结果仅保存在运行框架自身日志中）。

成本核算时请将辅助调用、Advisor 调用、摘要调用、格式修复调用及被拦截拒绝的调用全部计入物理调用开销；绘制智能体交互轮数曲线时再单独统计行动体轮数（actor turns）。模型调用失败、预算耗尽、传输故障、行动体退出状态与验证器最终评分均以独立字段分开记录。

## 原生 OpenAI 流式透传记录

原生 OpenAI 透传模式基于实际发往上游的请求体写出完整轨迹记录：`upstream_raws` 保存捕获的原始 SSE 分片、`choices_representation` 以及拼接派生的 `assembled_message`；上游原始 SSE 与发往客户端的 SSE 分别独立进行 Base64 编码，`provider_wire_capture` 记录底层传输字节与内容编码方式；EOF、`[DONE]`、中途断连与残缺字节均带显式状态标记。

流式用量统计取决于上游服务端是否返回用量块（OpenAI 客户端可通过 `stream_options.include_usage=true` 显式请求）。缺失用量时统一表示为 `usage: null`、`usage_reporting: "unknown"` 且各 token 细分字段未知。

```sh
self-context check-trace outputs/<run>/trace.full.jsonl.gz
```

轨迹检查命令会离线校验记录 Schema 与上游请求/响应配对完整性：只要任意一次物理调用的用量未知或不完整，总 token 汇总即返回 `null`，并由 `usage_complete`、`usage_unknown_calls`、`known_prompt_tokens` 与 `known_completion_tokens` 分别汇报覆盖率与已知局部小计（服务端明确汇报为 `0` 的用量仍保留为 `0`）。流式完成状态与基准评分请在各自记录文件中核对；关联多源日志时请保留调用 ID（重放的前端事件指向原有的物理模型调用）。

## 数据安全与隐私保护

运行日志可能包含基准测试参考答案与私有任务上下文。请将其存放在受权限保护的本地目录中，遵守各数据集许可证规定，并在公开分享前彻底脱敏密钥与敏感信息。虽然底层传输记录已自动剥离鉴权请求头，但请求体与响应体内容在对外发布前仍须人工审阅。
