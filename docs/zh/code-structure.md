# 共享实现与模块边界

[English](../code-structure.md) | **简体中文**

同一职责仅在归属它的唯一层级实现一次。各方法子目录与公共兼容模块可以指定默认参数或重导出符号，但绝不重复维护第二套控制器、解析器、重试循环、安装器或分词计数缓存。

| 职责范围 | 规范实现模块 | 调用方 |
|---|---|---|
| 上下文模式选择 | `self_context.engine.proxy.ptypes.pick_mode` | 网关 |
| OpenAI HTTP 重试循环 | `self_context.engine.proxy.upstream.Upstream._send` | 缓冲式原始请求与对话补全请求 |
| 缓冲式传输编码 / OpenAI SSE 组装 | `self_context.engine.proxy.sse` | 网关与流式审计证据记录 |
| 会话检查点归属与定时调度 | `self_context.engine.proxy.checkpoint` | 网关应用工厂 |
| 完整流式传输证据记录 | `self_context.providers.stream_record` | 透传摘要与完整轨迹记录 |
| 精确模型窗口计数 | `self_context.window_count` | 窗口门控服务（window gate）与 Spell 路由器 |
| Mem1 / Self-Compact 控制器与原生传输层 | `baselines.context_policies` | 各方法专属 CLI 与导入入口 |
| Context-Folding 原生桥接器 | `baselines.context_policies.folding_bridge` | 原生 / Terminal-Bench / QwenClawBench 适配变体 |
| OpenClaw 策略补丁 | `baselines.context_policies.openclaw` | Mem1 / Self-Compact 各模型变体 |
| Spell BrowseComp-Plus 执行入口 | `baselines.spell.bcp.spell_bcp_runtime` | Qwen3.6 / Qwen3.8 默认运行入口 |
| ACM 已安装智能体 | `harnesses.native.acm.AcmSmokeAgent` | 原生启动器与基线导入入口 |

## 模块边界准则

代理核心（`proxy`）反向不导入网关应用层。共享的 SSE 底层模块仅依赖 Python 标准库；会话检查点持久化仅依赖会话存储对象，而不绑定特定提供商或应用工厂。原生字节透传与缓冲式编码严格分离，确保原样保留上游字节流并正确传递 HTTP 连接取消信号。

每种传输协议仅维护一套规范编码器。流式组装器在选取第 0 个候选（choice 0）作为智能体动作的同时，完整保留全部分片以供审计取证，且仅在捕获字节未发生变化时复用解析缓存。

`Mem1` 与 `Self-Compact` 共享底层传输、控制器骨架与 CLI 管线，但各自的策略决策逻辑完全独立。`Context-Folding` 各变体保留各自所需的原生工具绑定与辅助调用逻辑；不同 Qwen 基座模型的运行入口仅负责绑定模型默认配置，而不复制执行主循环。

所有锁定版本的第三方源码快照及其许可证文件均保持原样不改；共享的自研胶水层不会篡改或混并上游核心算法。

## 测试覆盖

共享运行时测试全面覆盖配置差异、调用预算门控、请求体结构、发出的协议字节流、轨迹录制、子进程清理以及资源归属边界。所有公开导入路径与 CLI 命令在脱离源码目录、仅安装 wheel 的环境下同样直接可用。`make check` 运行常规格式化、静态检查与功能回归测试；分发包测试还会额外在全新安装的 wheel 环境中执行校验。
