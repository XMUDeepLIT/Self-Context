# 基线方法

[English](../baselines.md) | **简体中文**

所有基线策略均支持在 **BrowseComp-Plus**（830 个搜索任务）、**Terminal-Bench 2.1**（89 个代码任务）与 **QwenClawBench v1.1**（100 个工作流任务）上评测 **Qwen3.6-27B** 与 **Qwen3.8-27B**。`self_context` 负责统一调度，`benchmarks/baselines/` 存放各基线策略源码与适配器。Terminal-Bench / QwenClawBench 作业启动请参阅[原生已安装智能体启动](native-launch.md)，CLM 的 Docker 后端配置请参阅 [BrowseComp-Plus CLM](bcp-clm.md)。

## 源码来源与许可证

| 方法策略 | 上游项目 | 源码版本与引用 | 许可证 |
|---|---|---|---|
| Vanilla Harness | 项目内置透传基线（原生基线） | `src/self_context/engine/proxy` | Apache-2.0 |
| SLA | [stateless-language-agents](https://github.com/Alex-q-z/stateless-language-agents) | `1271183f6c73729d0c5e1602e12951fba59cf657` | 论文参考实现 |
| CLM | [context-language-models](https://github.com/facebookresearch/context-language-models) | `648a48b2b2305624b58204288367026823911828` + 内置补丁 | CC BY-NC 4.0 |
| Spell | [spell](https://github.com/lukejoconnor/spell) | `29cc920158124747022a6e5bc607c59ffd1e89ff` + 内置适配修改 | MIT |
| ACM | [agentic-context-management](https://github.com/lixiaochuan2020/agentic-context-management) | `f06f90e728af8580a4515812425c1620144145a2` | MIT |
| Context-Folding | [FoldAgent](https://github.com/sunnweiwei/FoldAgent) | `58a2d6964ecebe99940529eace50a0558901b8a5` | Apache-2.0 |
| Self-Compact | [selfcompact](https://github.com/tianjianl/selfcompact) | `12958172dacb77e71883d189b40638f693cd20de` | MIT；需保留 NOTICE |
| Mem1 | [MEM1](https://github.com/MIT-MI/MEM1) | `7571dccad9cbabc95ac7f46de4998e48a5472a19`（推理文件与许可证引用） | MIT |

再分发时必须完整保留各组件的许可证与声明文件。CLM 的非商业使用条款适用于拉取的上游源码及补丁衍生实现。两个记忆类方法目录（`Self-Compact` 与 `Mem1`）均包含共享的 SelfCompact 依赖及其许可证与 NOTICE。自研适配层采用 Apache-2.0，不改变第三方组件自身的许可约束。

## 获取与校验基线源码

在仓库根目录使用 Python 3.12 运行：

```sh
python scripts/vendor_baselines.py --verify
uv run --no-sync python -m pytest tests/test_baseline_sources.py -v

python scripts/vendor_baselines.py --fetch clm --destination external/clm
python scripts/vendor_baselines.py --fetch mem1 --destination external/mem1
python scripts/vendor_baselines.py --fetch folding --destination external/FoldAgent
```

拉取 `clm` 会检出锁定版本、应用 `patches/local.patch` 并校验文件哈希；拉取 `folding` 会获取 `verl` 所需的上游 FoldAgent 检出目录；`mem1` 的推理子集已内置在仓库中，其拉取命令直接复制本地文件与许可证，无需联网。拉取源码不会自动安装依赖或执行任何策略代码。

## 运行时依赖

Harbor 版本不同的基线必须使用相互隔离的虚拟环境：

- **SLA：** 基于 Python 标准库的适配器，包含 Advisor 与 Worker 提示词。
- **CLM：** Python `>=3.12,<3.14`、`harbor==0.16.1`、`litellm>=1.70,<2`、`tiktoken>=0.7`、`pyyaml>=6.0`。BrowseComp-Plus 检索使用包内 `self_context.engine.env_bcp`。
- **Spell：** 安装 Clojure CLI 与 Java 21，运行 `build_bundle.sh` 构建 Maven 依赖、AOT 编译类与 `jlink` 运行时。请将 `upstream/data/pricing.edn` 保留在运行时资源中，并使用 `upstream/deps.edn` 中的 Maven 锁定版本。Terminal-Bench 所需的 musl 垫片需单独提供；JRE、JAR 与构建产物属于外部资产。
- **ACM：** 沙箱内需要 mini-swe-agent **2.4.6**、litellm **1.86.2**、openai **2.53.0**、pydantic **2.12.5** 与 jinja2。导入行动体前需先准备两个载荷模块；离线安装器还需对应的源码与 wheel 资产。
- **Context-Folding：** 将 `SELF_CONTEXT_FOLDAGENT_PATH` 指向拉取的 FoldAgent 目录。依赖包括 `ray`、`tensordict`、`torch`、`transformers`、`numpy`、`omegaconf`、`aiohttp`、`httpx`、`pydantic`、`requests` 与 `unidiff==1.0.1`（具体版本范围请参考上游 `requirements.txt` 并解析完整环境）。BrowseComp-Plus 使用 `benchmarks/baselines/folding/run_bcp.py`，Terminal-Bench 使用 `benchmarks/baselines/folding/native_bridge_tb.py`，QwenClawBench 使用 `benchmarks/baselines/folding/native_bridge_qc.py`；共享的原生 CLI 证据处理位于 `benchmarks/baselines/context_policies/native_cli_evidence.py`。
- **Self-Compact / Mem1：** 两个目录各自包含控制器/桥接器及共享策略依赖，运行时需要 `httpx`、`transformers` 与所选分词器。请同时保留两个目录下的 `official/selfcompact/evaluation/browsecomp.py` 与 `official/mem1_public/Mem1/inference/data_pipelines.py`（`run_bcp.py` 在运行时读取）。OpenClaw 适配器需要通过 [QwenClawBench](qwenclawbench.md) 中说明的构建版本与补丁校验。

### 环境变量输入

请在运行时通过环境变量传入凭据，切勿写入源码资产或生成的作业配置中。Spell 需要设置 `OPENAI_API_KEY`。

| 变量名 | 含义 |
|---|---|
| `SELF_CONTEXT_MODEL_URL` | 供控制器/桥接器调用的完整 OpenAI 兼容 `/chat/completions` URL |
| `SELF_CONTEXT_API_BASE` | 供 Spell 与 Context-Folding 使用的模型 API 根地址 |
| `BCP_SEARCH_URL` | BrowseComp-Plus 检索服务根地址；Spell 会将其作为 `SPELL_BCP_URL` 传给 Clojure |
| `SELF_CONTEXT_QWEN_TOKENIZER_ROOT` | 分词器目录前缀（**必须包含末尾路径分隔符**）；查找时自动拼接 `model + '-FP8'` |
| `SELF_CONTEXT_FOLDING_BOOKKEEPING_TOKENIZER` | 独立于行动模型分词器的 `Qwen2.5-7B-Instruct` 记账分词器路径 |
| `SELF_CONTEXT_FOLDAGENT_PATH` | 拉取的 FoldAgent 检出目录 |
| `SELF_CONTEXT_SPELL_BASELINE`、`SELF_CONTEXT_ENGINE`、`SELF_CONTEXT_TASKS830_JSONL`、`SELF_CONTEXT_PYTHON`、`SELF_CONTEXT_SPELL_JOBS`、`SELF_CONTEXT_SHIM` | Spell 适配器路径配置；请使用包资源根目录、已准备的任务数据及全新输出目录 |
| `FOLD_ENDPOINT`、`FOLD_TOOL_WORKERS`、`FOLD_CPU_REQUEST` | Context-Folding 传输与工作线程参数（不会申请 Kubernetes Pod） |

## 预算上限与计费统计

| 方法策略 | 控制规则 |
|---|---|
| SLA | 单条 Worker 执行通道，每个 Advisor 周期最多 3 次尝试；Advisor 调用计入总用量。证据/结果/汇报上限为 500/600 字符，任务步数上限由运行框架决定。 |
| Spell（BCP） | 深度 31（对应 30 次链式模型调用），温度 0，关闭思考模式，窗口 131072；旧版 `--max-tokens` 默认 4096（可由运行配置覆盖）。 |
| Spell（原生基准） | 深度 100，shell 超时 600 秒，输出上限 32768，温度 0.6，top-p 0.95，开启思考模式。 |
| ACM（BCP） | `MAX_TURNS=30`，最多 30 次外部工具调用，辅助调用输出上限 4096；压缩与检索调用按 ACM 循环口径计入 token 用量。原生基准摘要器输出上限同样为 4096。 |
| Context-Folding（BCP） | 总模型调用上限 36 次（含 `branch`/`return`），外部工具调用上限 30 次，输出上限 1024，温度 0，种子 100，关闭思考模式，窗口 131072，使用内置 `toy_example.txt` 示例。 |
| Context-Folding（原生基准） | 总调用上限 100 次（含分支与辅助摘要），窗口 131072，输出上限不超过 32768，采样参数沿用原生请求。 |
| Self-Compact / Mem1 | 总调用上限 100 次（含探针、摘要与拒绝调用），窗口 131072。BCP：外部工具 30 次、输出 1024、关闭思考；TB/QC：输出 32768 并沿用原生采样参数。Self-Compact 触发门控：最小轮次 3、最小上下文 40000 tokens、探测周期 2，摘要请求共享输出上限。Mem1 保留初始提示词、最新响应与最新工具观测，统一使用配置的基座行动模型而非单独的强化学习微调检查点。 |

CLM 在 BrowseComp-Plus 与原生基准上的参数见下文。构造评测作业时请保持各方法专属预算配置相互独立。

## 已安装智能体（Installed-Agent）集成

ACM、Spell 与 CLM 在原生任务上以 Harbor 已安装智能体方式运行，模型后端指向显式提供的行动体 API 端点。

### ACM 载荷准备

```python
from baselines.acm.resources import stage_payload
payload = stage_payload(output / "acm-payload")  # new directory
launch_environment["NATIVE_POLICY_PAYLOAD"] = str(payload)
# Import the actor only after setting its environment.
```

`harnesses.native.policy_agent` 会在导入阶段读取 `NATIVE_POLICY_PAYLOAD`。该载荷包含 `harbor_acm.py` 与 `harbor_hooked_agent.py`；安装流程会将其上传至沙箱内的 `/tmp/mswea-config` 与 `/opt/harbor-acm-payload`，写入 `.pth` 并验证导入。行动体还依赖 `NATIVE_MINISWE_SOURCE` 与 `HARBOR_AGENT_OFFLINE_BUNDLE`（作业构造器会根据配置档案自动设置）。

`baselines.acm.resources.PAYLOAD_IMPORTS` 列出了必需导入项，`AGENT_PINS` 列出了锁定依赖版本。请使用 `benchmarks/baselines/acm/policy.yaml`：`step_limit: 100`、`cost_limit: 0`、`agent_class: harbor_acm.AcmAgent`、`model_class: harbor_acm.AcmModel`、摘要输出 4096、行动体温度 0.6、top-p 0.95、输出 32768 且 `drop_params: true`。

### CLM 安装与检索技能

```sh
python scripts/vendor_baselines.py --fetch clm --destination external/clm
python3.12 -m venv external/clm-venv
external/clm-venv/bin/python -m pip install -e external/clm
export PYTHONPATH="$PWD/external/clm/clm${PYTHONPATH:+:$PYTHONPATH}"
```

请在 Harbor 0.16.1 隔离环境中使用该检出目录下的 `clm_harness.clm_agent.harness:ClmAgent`。

`external/clm/clm/clm_harness/configs/bcp.yaml` 默认配置为：`CLM_EDIT_GATE: shrink`、步数 500、输出 4096、温度 0.7、top-p 0.95、命令超时 120 秒、持久化 bash、观测上限 60000、上下文预算 28672、预留空间 2048、提示比例 `0.25,0.5,0.75`、持续提示阈值 0.9、超限重试 6 次、重试余量 2048、收尾提示 3 次，并设置 `ctx_hint: default`、`task_template: open_problems`、`cost_metric: flops`、`flops_model_key: 27b`。

Qwen BCP 启动器会选择 `--clm-config bcp`，并覆盖为 `max_steps=30`、`temperature=0`、`enable_thinking=false`、挂载 BCP 检索技能及模型 API 地址。原生 TB/QC 则采用 100 步、温度 0.6、top-p 0.95、输出 32768、开启思考模式、`context_budget_tokens=32000`、`flops_model_key="27b"` 与 `cost_metric="usd"`。

面向远程沙箱时，请将检索服务 URL 绑定至生成的技能目录：

```python
from baselines.clm.skills import stage_skill
skill = stage_skill(output / "clm-bcp-skill", launch_environment["BCP_SEARCH_URL"])
actor_kwargs["skill_dirs"] = str(skill)
```

`stage_skill` 会复制 5 个源码/提示词文件并在副本中写入检索 URL，同时拒绝包含凭据的 URL 或已存在的目标目录。CLM 会将该技能挂载到 `/tmp/harbor_skills/<directory-name>`、加入 `PATH` 并注入 `SKILL.md`。

另一种方式是在**构造 `ClmAgent` 之前**设置宿主机 `BCP_SEARCH_URL` 并传入 `skill_env_keys="BCP_SEARCH_URL"`（仅在宿主机导出环境变量不会自动转发进沙箱）。未经 `stage_skill` 绑定的 `_bcp_call.py` 在导入或执行时同样要求已设置 `BCP_SEARCH_URL`。

### Spell 资源校验

```python
from baselines.spell.resources import validate_resources
validate_resources(launch_environment, bundle_path)
```

解析行动体前必须提供编译好的运行时包、包含 `musl_shim.sh` 的 `SELF_CONTEXT_SHIM` 目录、`SELF_CONTEXT_API_BASE` 与 `OPENAI_API_KEY`（适配器在导入时读取垫片与 API 地址）。即使在 glibc 任务上也必须提供该垫片（此时为空操作）。如需指定自定义运行时包路径，可通过行动体 kwargs 传入 `bundle_path`。

原生评测作业使用 **`harnesses.native.spell_agent:SpellTBAgent`** 封装类以持久化请求/响应文件与执行轨迹；`build_installed_job` 会自动选择该类并开启轨迹记录。

## 记忆类基线运行器帮助信息

```sh
for method in selfcompact mem1; do
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$PWD/src:$PWD/benchmarks/vendor/bcp/src:$PWD/benchmarks/baselines/$method" \
  BCP_ROOT="$PWD/benchmarks/vendor/bcp" \
  python3.12 "benchmarks/baselines/$method/run_bcp.py" --help
done
```

## Context-Folding 记账分词器

下载 `Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28` 的 7 个分词器/许可证/配置文件，并在导入 Context-Folding 运行器前设置路径：

```sh
python -B scripts/download_tokenizers.py --tokenizer folding_bookkeeping \
  --output-dir "$PWD/aux-tokenizers"
export SELF_CONTEXT_FOLDING_BOOKKEEPING_TOKENIZER="$PWD/aux-tokenizers/Qwen/Qwen2.5-7B-Instruct"
```

Context-Folding 的记账分词器与行动模型分词器相互独立。所选文件清单及 BrowseComp-Plus 检索分词器配置详见[数据集与辅助分词器](datasets.md#分词器角色)。
