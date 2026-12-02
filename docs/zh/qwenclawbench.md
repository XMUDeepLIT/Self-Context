# QwenClawBench 原生执行指南

[English](../qwenclawbench.md) | **简体中文**

QwenClawBench 使用数据集 **skylenage-ai/QwenClawBench v1.1（100 个任务）** 及上游仓库 `https://github.com/SKYLENAGE-AI/QwenClawBench.git` 的锁定提交 `ca8af7f914f76082b4c27c21481da2495a5d5125`，并附带内置补丁 `benchmarks/harnesses/qwenclawbench/patches/local.patch`。请提供附带受信 SHA-256 清单的数据集导出目录（未锁定特定 Hugging Face 修订号）。

根据对比策略选择对应的行动体接口路径：

- **官方 OpenClaw 行动体：** `self-context run` 自动拉起策略服务或 Self-Context 网关，由 QwenClawBench 运行器通过 AgentENV 统一管理任务工具、工作区传输、对话记录与评分。
- **Harbor 已安装行动体：** ACM、Spell 与 CLM 使用转换后的 Harbor 任务及各自已安装的行动体类，详见[原生已安装智能体启动](native-launch.md)。

两条路径均需准备 [AgentENV 配置档案](agentenv.md)，其中需包含转换后的任务目录、`assets.qc_dataset` 以及覆盖全部 100 个任务 ID 的模板映射表。官方运行器要求所有任务共用同一个预装了 OpenClaw 工具链、`node` 用户及评分依赖的共享模板（OpenClaw 镜像/构建产物与远端模板需单独准备，运行时统一通过 AgentENV 调度）。

## 将数据集转换为 Harbor 格式

转换脚本完全离线运行，不发起任何 API 调用，也不会构建容器镜像。先解析一次包资源根目录（限定作用域的 `PYTHONPATH` 同样兼容独立的原生 Python 解释器）：

```sh
RELEASE_ROOT="$(python -m self_context.resources)"
```

```sh
PYTHONPATH="$RELEASE_ROOT:$RELEASE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  python3.12 -m harnesses.qwenclawbench.convert \
  --dataset /path/to/vetted-qc-dataset \
  --manifest /path/to/qc-dataset.manifest.json \
  --out /path/to/new-qc-harbor-tasks \
  --image 'your-openclaw-image@sha256:YOUR_64_HEX_DIGEST'
```

请将镜像占位符替换为真实校验摘要；或者使用 `--prebuilt-template YOUR_VERIFIED_OPENCLAW_TEMPLATE` 替代 `--image`（保留任务镜像声明并在同级生成模板映射表，无需构建或拉取镜像）。转换器会写出任务指令、工作区初始资产、schema-1.1 任务配置，并将官方评分文件单独存放在与行动体工作区隔离的 `tests/` 目录下。正式准备配置档案前请先为转换后的任务目录生成受信清单。

ACM、Spell 与 CLM 通过 `harnesses.native.launch.build_installed_job` 构造并发度为 100 的评测作业。请设置 `JUDGE_BASE_URL`、`JUDGE_API_KEY` 与 `JUDGE_MODEL`（Harbor 0.20 验证器配置仅存储 `${JUDGE_*}` 引用而不落盘明文密钥）。验证器会将行动体日志转换为 OpenClaw 对话记录格式并调用官方自动/裁判评分逻辑（评分器代码位于 `benchmarks/harnesses/qwenclawbench/grader/`）。

## 通过 AgentENV 运行官方 OpenClaw 行动体

请准备一个仅在 `openclaw.json` 中声明目标提供商的最小化 OpenClaw 配置目录，切勿直接指向包含历史会话、其他智能体、工作区或无关个人文件的日常主目录。API 密钥应存放在独立的私有运行时环境文件（权限 `0600`）中，不得混入准备资产。运行器会自动将提供商 `base_url` 替换为显式指定的策略桥接地址、设置 131072 token 上下文窗口与模型 ID，并注入隔离的会话请求头。

```sh
PYTHONPATH="$RELEASE_ROOT:$RELEASE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  python3.12 -m harnesses.qwenclawbench \
  --profile /path/to/stage/profile.json \
  --model Qwen3.8-27B \
  --policy vanilla \
  --run-name q38-vanilla-qc-a \
  --provider your-provider \
  --base-url https://your-explicit-policy-bridge.example/v1 \
  --openclaw-home /path/to/minimal-openclaw-config \
  --runtime-env /path/to/private-runtime.env \
  -- \
  --model your-provider/Qwen3.8-27B \
  --judge Qwen3.8-27B \
  --concurrency 100 --runs 1 \
  --output-dir /path/to/new-results \
  --log-file /path/to/new-results/benchmark.log
```

`self-context run` 会自动组装上述参数向量、启动包内策略服务与运行专属的裁判转发器，并注入显式的 AgentENV / 模型 / 裁判环境变量。若手动直接运行该模块命令，请先自行启动目标策略服务并传入其 URL。数据集固定从配置档案读取（拒绝通过 CLI 覆盖数据集路径，也拒绝传入 Docker/镜像/清理相关选项）；封装层会将所选裁判模型转发给 `grade_task`。

注意：该 AgentENV 运行器不能仅靠修改守护进程环境变量就直接充当 Docker 运行器；宿主机直连 Docker 与 DinD 需要单独完成环境与工作区适配验证，详见[执行环境](execution-environments.md)。

`Self-Compact` 与 `Mem1` 还需额外传入以下参数：

```text
--policy selfcompact --exact-context-delegate --patch-receipts /path/to/new-run/patch-receipts
```

运行 `Mem1` 时将策略名改为 `mem1`。这两种策略会将原始字符超限与 CLI 压缩逻辑委托给各自的精确上下文桥接器处理，强制要求容器内 OpenClaw 压缩模块的 SHA-256 精确匹配 `dcf5a830d0002b9eeb7a8b273539bf405735fab556c99a01b6b4baa0c9630c7e` 且选择守卫唯一命中；运行器在打补丁后会执行 `node --check` 语法校验，并将补丁回执写到源码资产之外（不匹配的 OpenClaw 构建版本会被直接拒绝）。两者的策略服务均限制最多 100 次模型调用与 131072 token 上下文窗口；其余方法不会应用该补丁。

启动前请确认远端模板权限、Python/Node 依赖、策略桥接配置及裁判凭据均已就绪。运行器会自动传输工作区、收集对话记录、校验分块上传完整性，并确保仅清理本次运行创建的沙箱实例。

## Harbor 版本隔离

ACM 与 Spell 使用 Harbor 0.20.0（其中 ACM 同时使用 mini-swe-agent 2.4.6）；CLM 在独立虚拟环境中使用 Harbor 0.16.1，搭配 `harnesses.native.agentenv16:ClmAgentEnv` 与 `clm_harness.clm_agent.harness:ClmAgent`；Spell 使用 `harnesses.native.spell_agent:SpellTBAgent` 持久化请求/响应与轨迹文件。所有已安装智能体作业均固定 `n_attempts=1`，详见[原生已安装智能体启动](native-launch.md)。
