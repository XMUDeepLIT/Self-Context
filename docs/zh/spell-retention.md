# Spell 录制与取消机制

[English](../spell-retention.md) | **简体中文**

Terminal-Bench 2.1 与 QwenClawBench 选择器统一使用 `harnesses.native.spell_agent:SpellTBAgent`，该类在 `baselines.spell.spell_tb_agent:SpellTBAgent` 基础上扩展了远端 I/O 持久化录制、响应文件原子同步以及任务取消清理机制（BrowseComp-Plus 使用独立的运行入口）。

## 远端调度与响应移交

行动体负责提供提示词、模型提供商、采样参数、调用深度、金额预算、shell 超时时间、JVM 参数及 `spell.benchmark-api` 主入口。安装阶段会将 I/O 插桩资产上传至沙箱内 `/opt/self-context-spell-io`；启动脚本在进入 `-m spell.benchmark-api` 之前先通过 Clojure 的 `-i` 参数加载 `retention.clj`。

当 Harbor 解析完运行用户、工作目录与环境变量且 AgentENV 完成环境映射后，封装层会拦截行动体调度，并通过 `exec` 使远端命令句柄直接持有 JVM 进程本身。

`SpellResponseEnvironment` 等待远端命令返回终态 `ExecResult`，随后通过 `download_file(source_path, target_path)` 拉取远端 `spell-response.json`，并在行动体恢复检查响应之前将字节原子发布至宿主机目标路径。若调度期间抛出异常或收到取消信号，则转入下述取消清理分支；若文件传输失败或 JSON 非法，则抛出调用次数未知的 I/O 同步错误，同时保留损坏的原始响应字节以供故障排查。

## 取消与优雅清理流程

封装层全程持有远端命令句柄（包括在取消竞态期间刚返回的句柄），并对 SDK 等待调用加挂屏蔽保护（shield）以确保事件读取通道在清理阶段依然可用。在向上继续抛出 `CancelledError` 之前，封装层按顺序执行以下步骤：

1. 暂停（SIGSTOP）所属 PID，写入取消标记文件，发送 `SIGTERM`，再恢复进程运行以触发 JVM 关闭钩子（shutdown hook）；取消标记会立即阻断新的受插桩模型调用与工具调用。
2. 最多等待 8 秒，供 JVM 完成优雅停机与轨迹导出。
3. 若超时仍未退出，则对所属句柄发送 `SIGKILL`；JVM 关闭钩子会一并终止其子孙进程（包括阻塞中的 `io/sh` 子进程）。
4. 写出取消清理回执文件，随后重新抛出取消异常，以便 Harbor 的后续日志收集阶段完整回收清理后的沙箱日志。

若调度在返回远端句柄之前即发生卡死，回执会记录为 `dispatch-handle-pending-unknown`，迟到的句柄一旦抵达仍会被立即终止；若沙箱已不可达，回执中会显式记录清理失败状态。

## 事件日志与落盘产物

沙箱内 `/logs/agent/spell-retention/` 包含以下文件：

- `events.ednlog`：每次写入均同步刷盘的仅追加 EDN 事件日志，记录节点检查点、提供商请求/返回/错误/用量，以及 `io` 工具调用/返回/错误；通过调用 ID 将入参与返回结果精确配对。日志条目忠实反映被调用的底层 API（例如 `io/sh-test` 返回惰性闭包时，实际执行会作为独立事件记录）。
- `trace-checkpoint.edn`：原生轨迹 `atom` 的原子快照（包含尚未执行完毕的节点）。
- 录制启动事件与 JVM 停机事件。若遭遇强制 `SIGKILL`，可能残留未完成的在途调用并缺失停机事件；解析时请读取末尾半截损坏记录之前的全部完整条目。

Spell 自身在正常结束时会写出最终的 `spell-trace` 与 `spell-response.json`，而上述 `spell-retention` 日志则提供运行中途的完整增量状态。`spell-retention.json` 记录进程归属与清理结果：若缺少最终用量汇总，运行后的调用次数、token 数与费用字段均置为 `null`；已完成的往返交互与挂起未决的调用分开统计。本地记录为 `0` 的货币开销需结合外部定价表方可用于金额核算；底层 HTTP 字节录制则在模型传输层统一配置。

## 本地 JVM 闭环自检

准备好编译完成的 Spell 运行时后，可指定全新的私有输出目录执行离线回环验证：

```sh
PYTHONDONTWRITEBYTECODE=1 python -B scripts/verify_spell_retention_jvm.py \
  --runtime /path/to/compiled/spell --output /private/new-spell-io-check
```

该脚本将编译后的 Spell 运行时对接本地回环 HTTP 模拟服务，依次覆盖正常完成、`SIGTERM` 时存在在途模型/工具调用以及 `SIGKILL` 强制终止三种场景下的日志留存完整性，并将请求、日志、轨迹与清理回执写入指定输出目录。
