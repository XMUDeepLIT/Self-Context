# 实验运行指南

[English](../running.md) | **简体中文**

请使用 Python 3.12。支持的基座模型为 `qwen36`（Qwen3.6-27B）与 `qwen38`（Qwen3.8-27B）；支持的评测基准为 `bcp`（830 个搜索任务）、`tb21`（89 个代码任务）与 `qwenclaw`（100 个工作流任务）。

## 运行前预检（Preflight）

准备复现实验前请先运行 `self-context doctor`。可通过 `--benchmark bcp`、`--benchmark tb21` 或 `--benchmark qwenclaw` 执行特定基准的就绪检查；仅在需要执行显式只读服务连通性探测时追加 `--live`。`doctor` 不会安装依赖、不会改写配置档案、不会启动沙箱，也不会发起正式实验。

## 配置本地路径与服务端点

从源码检出目录运行时，请将 `SELF_CONTEXT_ROOT` 指向源码根目录；从已安装的 wheel 运行时，请保持 `SELF_CONTEXT_ROOT` 未设置（`unset`）。请先参照[模型检查点与推理服务](models.md)和[数据集与辅助分词器](datasets.md)完成模型下载与数据构建。

```sh
export MODEL_DIR=/path/to/local/models/Qwen
export DATA_DIR=/path/to/prepared/data
export OUTPUT_DIR=/path/to/new/results
export MODEL_BASE_URL=http://model-server:8000/v1
export MODEL_API_KEY=EMPTY
export JUDGE_BASE_URL=http://judge-server:8000/v1
export JUDGE_MODEL=Qwen3.8-27B
RELEASE_ROOT="$(python -m self_context.resources)"
```

如需真实鉴权，请在私有环境中传入模型与裁判密钥。API 根地址均以 `/v1` 结尾。行动模型分词器路径为 `$MODEL_DIR/{Qwen3.6-27B,Qwen3.8-27B}-FP8`；BrowseComp-Plus 还需准备 `$MODEL_DIR/Qwen3-8B` 与 `$DATA_DIR/bcp/build`。

## 选择并启动单组实验

```sh
MODEL=qwen38
BENCHMARK=bcp
SEED=0
self-context run --model "$MODEL" --benchmark "$BENCHMARK" \
  --method self-context --seed "$SEED" --limit 2 --dry-run
```

`--dry-run` 用于检查展开后的完整启动命令与缺失资源项，不会拉起子进程或创建输出目录。移除 `--dry-run` 可执行双任务冒烟测试；去掉 `--limit` 则运行完整基准集。正式实验使用随机种子 `0`、`1`、`2` 完成三次独立重复运行。每次运行必须指定全新的输出位置（已存在的输出目录会被拒绝，且不设隐式断点续跑或基础设施层自动重试）。

| 方法名称 | CLI `--method` | 额外准备要求 |
| --- | --- | --- |
| Self-Context | `self-context` | 内置网关与适配器 |
| Vanilla Harness | `vanilla` | 内置网关与适配器（原生基线） |
| SLA | `sla` | 内置网关与适配器 |
| CLM | `clm` | `SELF_CONTEXT_CLM_PATH`、`CLM_PYTHON`、Harbor 0.16.1 配置档案 |
| Spell | `spell` | BCP 需 `SPELL_BUNDLE`、`SPELL_RUNTIME_ROOT`；原生基准需 `SELF_CONTEXT_SHIM/musl_shim.sh` |
| ACM | `acm` | 内置控制器与 `benchmarks/baselines/acm/policy.yaml` |
| Context-Folding | `context-folding` | `SELF_CONTEXT_FOLDAGENT_PATH`、`SELF_CONTEXT_FOLDING_BOOKKEEPING_TOKENIZER`；BCP 还需 `FOLD_CPU_REQUEST`、`FOLD_TOOL_WORKERS` |
| Self-Compact | `self-compacting` | 其基线清单所列的源码输入 |
| Mem1 | `mem1` | 其基线清单所列的源码输入 |
| `w/o` $\mathcal{T}$ | `graph-only` | 统一引擎上下文配置方案（不含历史管理） |
| `w/o` $\mathcal{G}$ | `fold-only` | 统一引擎上下文配置方案（不含图管理） |
| `w/o` $\mathcal{T}$ `and` $\mathcal{G}$ | `flat-xml` | 统一引擎上下文配置方案（不含 $\mathcal{T}$ 与 $\mathcal{G}$，XML `<commit>` 对照） |

各基线的输入准备详见[基线方法](baselines.md)，组件消融控制详见[组件消融](ablations.md)。

## BrowseComp-Plus 预算上限与路由

| 行动体 / 方法 | 预算上限 |
| --- | --- |
| Vanilla Harness / Self-Context / ACM | 30 个行动轮次；单次回复上限 1,024 tokens |
| Context-Folding | 36 次模型调用；30 次外部工具调用 |
| Self-Compact / Mem1 | 100 次总模型调用（含策略探测与摘要调用） |
| Spell | 深度 31（30 次链式模型调用）；单次回复上限 4,096 tokens；单趟执行 |
| CLM | 30 步；28,672 token 上下文预算；单次回复上限 4,096 tokens；关闭思考模式 |

执行计划会完整打印各项预算参数。每次 BrowseComp-Plus 运行均自动启动一个专属的 131,072 token 模型窗口门控（包括直连基线与 Spell）。可通过 `POLICY_PROXY_PORT` 与 `BCP_GATE_PORT` 指定固定端口，省略时由启动器自动分配空闲端口。Spell 的配置树会自动复制到运行专属启动目录旁，以确保相对提示词路径正常解析。

## 基于宿主机 Docker 运行 BCP CLM

BrowseComp-Plus 上的 CLM 采用宿主机直连 Docker（开启 host 网络模式）、Harbor 0.16.1 与 `python:3.13-slim` 镜像。请先安装 Docker CLI 与 Compose 插件、连接本地 Unix 套接字守护进程并提前缓存该镜像（Terminal-Bench 2.1 与 QwenClawBench 则使用 AgentENV）。

准备全新的配置档案：

```sh
export BCP_SEARCH_URL=http://127.0.0.1:18490
export CLM_PYTHON=/path/to/clm-runtime/bin/python
export SELF_CONTEXT_CLM_PATH=/path/to/pinned-clm-checkout
PYTHONPATH="$RELEASE_ROOT:$RELEASE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  python -m harnesses.bcp_clm prepare \
  --backend docker --tasks "$DATA_DIR/bcp/build/tasks830.jsonl" \
  --output "$DATA_DIR/bcp-clm-docker" --owner my-run-owner \
  --service-url "$BCP_SEARCH_URL" \
  --harbor-asset /path/to/harbor16-export \
  --harbor-manifest /path/to/harbor16.manifest.json
export BCP_CLM_PROFILE="$DATA_DIR/bcp-clm-docker/profile.json"
self-context run --model qwen38 --benchmark bcp --method clm --seed 0 --limit 2 --dry-run
```

按 [BrowseComp-Plus CLM](bcp-clm.md) 说明在 `BCP_SEARCH_URL` 启动 `benchmarks/baselines/clm/bcp_search_service.py`。宿主机网络模式下的容器可直接访问本地回环检索服务；CLM 模型客户端运行在宿主机侧，无需配置 `BCP_MODEL_PUBLIC_URL` 或 E2B 凭据。

若改用 `--backend agentenv --template VERIFIED_TEMPLATE` 准备档案，则需提供 E2B 连接参数、`AGENTENV_OWNER` 以及从沙箱内部可路由访问的语料服务地址（不得使用回环地址或通配监听地址），且运行后端必须与配置档案一致。发往行动体的任务仅含问题文本，标准答案与裁判打分均保留在宿主机侧；容器提取验证器写出的哨兵奖励值并非 BrowseComp-Plus 最终得分。

## 基于 AgentENV 运行 Terminal-Bench 与 QwenClawBench

请设置 `E2B_API_URL`、`E2B_SANDBOX_URL`、私有 `E2B_API_KEY` 与 `AGENTENV_OWNER`，并参照[原生已安装智能体启动](native-launch.md)准备好配置档案与隔离解释器：

- Harbor 0.20.0：`TB21_PROFILE`、`QWENCLAW_PROFILE`、`NATIVE_PYTHON`。
- CLM / Harbor 0.16.1：`TB21_CLM_PROFILE`、`QWENCLAW_CLM_PROFILE`、`CLM_PYTHON`。
- OpenClaw QwenClawBench 行动体：`QWENCLAW_PYTHON`、`QWENCLAW_OPENCLAW_HOME`、`QWENCLAW_PROVIDER` 及裁判服务配置。

请保持解释器路径原样传入（包含虚拟环境的 `bin/python` 符号链接）。ACM、Spell 与 CLM 使用各自的已安装行动体；其余方法在 Terminal-Bench 上默认使用 `benchmarks/configs/native/mini_swe.yaml`（可通过 `NATIVE_METHOD_CONFIG` 覆盖），在 QwenClawBench 上使用 OpenClaw。全量评测默认并发数在 Terminal-Bench 上为 89，在 QwenClawBench 上为 100，均固定单次尝试（`n_attempts=1`）且零基础设施重试。

对于运行在沙箱虚拟机内部的客户端，需指定宿主机对沙箱暴露的可达地址：

```sh
export NATIVE_ADVERTISE_HOST=your-launch-host.example.org
export POLICY_PROXY_PORT=8420  # optional fixed port
```

监听器绑定在 `0.0.0.0` 或 `::`，沙箱侧 URL 使用 `NATIVE_ADVERTISE_HOST` 加同一端口号，而宿主机本地健康探针仍走回环地址（若显式设置了 `NATIVE_POLICY_PUBLIC_URL`，其值必须与派生出的监听器 URL 完全一致）。请确保沙箱可访问该监听端口，并在网络边界做好访问控制。

ACM 与 Spell 通过原始模型传输层转发；代理类方法经过 Self-Context 网关；记忆/折叠策略方法经过本次运行专属的策略服务端；原生 CLM 的模型客户端直接运行在宿主机侧。Terminal-Bench 与 QwenClawBench 保持 262,144 token 模型窗口。

请设置不同于 `MODEL_API_KEY` 的独立 `GATEWAY_API_KEY` 用于沙箱入站鉴权：沙箱内部仅持有入站令牌（未启用时为 `EMPTY`），而真实上游提供商密钥始终留在宿主机进程内。公开传输层与策略服务均会校验该入站密钥（健康检查保持可访问）。启动器会为每次运行生成隔离的私有 QwenClawBench 配置与 `0600` 权限环境文件，不会拷贝无关提供商或其认证头。

## QwenClawBench 裁判转发与用量统计

每次 QwenClawBench 运行均会自动启动裁判转发器（judge forwarder）。请设置裁判服务的 `JUDGE_BASE_URL`、`JUDGE_MODEL` 与私有 `JUDGE_API_KEY`。宿主机侧评分器通过回环地址访问转发器；沙箱内原生验证器（含 QwenClawBench CLM）通过基于 `NATIVE_ADVERTISE_HOST` 派生的地址访问，并使用网关入站令牌鉴权，真实上游裁判密钥仅保留在宿主机转发进程中。

`judge-wire.full.jsonl`（权限 `0600`）完整记录请求/响应字节流、重试、HTTP 错误与中断响应，不包含请求头或异常堆栈文本。`usage.json` 与 `run.json` 将裁判模型、行动模型与上下文管理调用的用量严格分开统计（含失败与未完成请求）；未知用量记为 `null`，并单独列出已观测到的局部小计。

针对 `Self-Context`、`SLA` 及各消融变体的 OpenClaw 配置会自动开启 `compat.supportsUsageInStreaming=true`（搭配 `openai-completions`），使流式响应返回精确用量；其余方法保留各自原有的流式设置。

## 运行输出目录

实验产物写入 `$OUTPUT_DIR/<model>/<benchmark>/<method>/seed-<seed>/`：`grades.json` 保存验证器评分，`run.json` 保存运行状态与元数据，默认开启完整轨迹与报文录制。评分完成度、行动体退出状态与录制完成度三者独立追踪；即使模型因触及预算上限停止或进程异常退出，已生成的有效评分依然保留可用。多轮聚合方法见[结果汇总与聚合](results.md)。运行时配置与完整轨迹可能包含基准任务内容及敏感凭据，请妥善限制目录访问权限。
