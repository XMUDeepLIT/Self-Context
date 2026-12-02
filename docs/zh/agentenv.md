# AgentENV 配置

[English](../agentenv.md) | **简体中文**

Terminal-Bench 2.1 与 QwenClawBench v1.1 默认通过 E2B SDK 使用预构建的 AgentENV 沙箱。关于 AgentENV、DinD 与宿主机 Docker 方案的对比，请参阅[执行环境](execution-environments.md)。请使用 Python 3.12，并为 Harbor **0.20.0**（ACM / Spell）与 **0.16.1**（CLM）配置相互隔离的虚拟环境。ACM 还额外依赖 mini-swe-agent **2.4.6** 及离线运行时包。安装与作业启动命令详见[原生已安装智能体启动](native-launch.md)。

## 必需资产

准备配置档案（profile）前需提供以下本地资产：

- 任务导出目录及其受信的 SHA-256 清单。
- 满足 `benchmarks/configs/provenance/native_sources.json` 所列目录结构与版本要求的 Harbor 源码/包导出。
- 面向 ACM 的 mini-swe-agent 源码，以及包含 CPython、`uv`、wheels、依赖清单与 musl 修复垫片的离线运行时包。
- 覆盖全部任务的“任务 ID -> 模板 ID”映射表。Terminal-Bench 支持每题独立模板；官方 QwenClawBench 运行器要求所有任务共享同一个 OpenClaw 模板。
- 对于 QwenClawBench，除转换后的 Harbor 任务外还需提供原始数据集导出；沙箱模板必须预装 OpenClaw 及其工具、`node` 用户与评分依赖。

本地准备阶段仅校验本地资产清单；远端模板可用性与服务端沙箱并发配额需单独核实（默认单作业并发数为 Terminal-Bench 2.1 的 89 与 QwenClawBench v1.1 的 100）。

每个资产目录都对应一份存放在**该目录外部**的校验清单：

```json
{
  "schema": 1,
  "source": "owner-maintained artifact identifier",
  "license": "component license and notices identifier",
  "files": {"relative/path": "64-character SHA-256"}
}
```

对于依赖目录请使用 `harnesses.native.assets.digest_tree(Path(...))` 生成摘要；对于任务/数据集目录请使用 `digest_tree(Path(...), task_assets=True)`，以保留项目自身名为 `tests` 或 `logs` 的测试固件。请从资产维护方获取受信清单，遇到哈希不匹配时务必先排查原因再决定是否更新。切勿将凭据、`.env`、作业输出或工作区混入依赖导出目录。

## 配置档案（Profile）

档案中的路径可为相对于该档案文件的相对路径，或绝对路径：

```json
{
  "schema": 1,
  "benchmark": "terminal-bench",
  "harbor_version": "0.20.0",
  "tasks": "assets/tb-tasks",
  "task_manifest": "manifests/tb.json",
  "template_map": "templates.json",
  "owner": "your-explicit-owner",
  "assets": {
    "harbor": {"path": "assets/harbor", "manifest": "manifests/harbor.json"},
    "mini_swe": {"path": "assets/mini-swe-agent", "manifest": "manifests/mini.json"},
    "offline_bundle": {"path": "assets/offline-bundle", "manifest": "manifests/runtime.json"}
  }
}
```

对于 CLM，请将 `harbor_version` 设为 `"0.16.1"` 并指向对应的 Harbor 导出目录，同时省略 `mini_swe` 与 `offline_bundle` 资产。对于 QwenClawBench，请将 `benchmark` 设为 `qwenclawbench`，并新增包含 `path` 与 `manifest` 的 `assets.qc_dataset`（该目录内含数据集的 `tasks/` 与 `assets/`，顶层 `tasks` 字段则指向转换后的 Harbor 任务目录）。

`templates.json` 是将每个任务目录 ID 映射到预构建模板 ID 的 JSON 对象，其键集合必须与任务集合完全一致。

## 准备与校验

从密钥管理系统或私有终端会话加载连接凭据：

```sh
export E2B_API_URL='https://your-agentenv-api.example'
export E2B_SANDBOX_URL='https://your-agentenv-sandbox.example'
export E2B_API_KEY='your-runtime-secret'
export AGENTENV_OWNER='your-explicit-owner'
python3.12 scripts/check_native.py --profile /path/to/profile.json --check-env
python3.12 scripts/prepare_native.py --profile /path/to/profile.json --output /path/to/new-stage
python3.12 scripts/check_native.py --profile /path/to/new-stage/profile.json --check-env
```

`AGENTENV_OWNER` 必须与档案中的 `owner` 一致。准备脚本会校验本地资产并复制到全新输出目录，期间不会发起任何远程服务调用，也不会覆盖已有目录。若准备中断失败，请先清理残留输出目录再重试。配置档案仅记录路径与归属者标识，严禁写入连接密钥。

## 运行时行为

- `harnesses.native.agentenv:AgentEnvEnvironment` 服务于 Harbor 0.20.0；`harnesses.native.agentenv16:ClmAgentEnv` 服务于 Harbor 0.16.1 上的 CLM。
- `AGENTENV_PATH_MAP` 可按需提供任务 ID 到 `PATH` 的 JSON 映射。执行前会自动清理模板内置的代理与镜像源配置；[可选访客出站代理](terminal-bench.md#可选访客出站代理)可单独配置。
- 行动体初始化阶段会上传任务环境或 QwenClawBench 工作区。镜像内预置的 `/tests` 会在行动体启动前移除，验证器文件仅在评分阶段上传；QwenClawBench 工作区归属用户为 `node:node`。
- 单文件上传会校验分块大小及合并后的 SHA-256；目录上传采用带校验的归档传输，上传失败将直接中止当前试验（trial）。
- `harnesses.native.offline_agent:MiniSweAgentOffline` 负责安装离线控制器；`harnesses.native.policy_agent:MiniSweAgentOurs` 在此基础上挂载指定策略载荷及规则池传输/合并逻辑。直接调用方必须在导入行动体前设置 `NATIVE_POLICY_PAYLOAD`，主实验启动器会自动完成 ACM 载荷准备。

## 许可证说明

分发时请完整保留 `benchmarks/harnesses/NOTICE.md` 以及 `benchmarks/harnesses/licenses/` 下的 Harbor Apache-2.0、mini-swe-agent MIT 与 QwenClawBench MIT 许可证声明。外部任务集、wheel 包、OpenClaw 资产及策略包各自遵循其访问与再分发条款。
