# 原生已安装智能体启动

[English](../native-launch.md) | **简体中文**

ACM、Spell 与 CLM 在 Terminal-Bench 2.1（89 个任务）与 QwenClawBench v1.1（100 个任务）上作为 Harbor 已安装智能体（installed agents）运行。运行前需提供模型服务端点、任务配置档案（profile）及 AgentENV 连接参数。每个作业固定使用 `n_attempts=1`；多次独立重复实验请分别生成独立的作业配置。全局沙箱资源准入由 AgentENV 服务端统一管控。

## 1. 导入原生依赖资产

依赖导入与配置档案准备仅读取并复制本地文件；环境安装使用 `uv`/`pip`，而实际执行生成的 Harbor 命令才会真正启动沙箱试验。请在发布根目录下使用 Python 3.12 运行以下命令。

若本地已准备好符合标准目录结构的原生源码树：

```sh
python3.12 scripts/prepare_native.py \
  --source-root /path/to/native-sources \
  --output /path/to/new/native-dependencies
```

该命令会导入以下组件：

- `tb21/harbor`：Harbor 0.20.0 源码。
- `tb21/harbor_ext/agents/mini-swe-agent-local/mini-swe-agent`：mini-swe-agent 2.4.6 源码。
- `swepro/agent-mini-swe-local-musl`：离线安装器、wheels、CPython、`uv` 与 musl 修复垫片。

也可以分别显式指定各组件路径：

```sh
python3.12 scripts/prepare_native.py \
  --harbor-source /supplied/harbor-source \
  --mini-swe-source /supplied/mini-swe-agent-source \
  --offline-bundle /supplied/offline-runtime-bundle \
  --output /path/to/new/native-dependencies
```

输出目录包含源码与运行时资产、各组件的 SHA-256 校验清单以及 `dependencies.json`。导入过程会核验必需的文件布局与依赖版本号，随后为导入内容生成清单文件（二进制离线运行时包需另行提供）。

### CLM 依赖导出

CLM 在独立虚拟环境中使用 Harbor 0.16.1。请提供同时包含 `harbor/` 与 `harbor-0.16.1.dist-info/` 的已安装分发包根目录：

```sh
python3.12 scripts/prepare_native.py \
  --harbor-version 0.16.1 \
  --harbor-source /path/to/clm-site-packages \
  --output /path/to/new/clm-native-dependencies
```

该导出目录必须包含完整的包文件、元数据与许可证声明，且明确声明版本为 Harbor 0.16.1；生成的清单用于保障后续准备内容未被篡改，作业构造器会将其前置加入 `PYTHONPATH`。

### 安装隔离解释器环境

在发布根目录下通过一条命令同时创建主开发环境与两个隔离的行动体环境：

```sh
./scripts/setup.sh --native
export NATIVE_PYTHON="$PWD/benchmarks/configs/environments/native/.venv/bin/python"
export CLM_PYTHON="$PWD/benchmarks/configs/environments/clm/.venv/bin/python"
```

两个行动体子项目各自维护独立的 `uv.lock`，分别安装带 E2B 扩展的 Harbor 0.20.0 与 0.16.1，期间不会启动沙箱或下载模型权重。若只需安装其中一个环境，可执行 `./scripts/setup_native.sh --only native` 或 `--only clm`。依赖细节见[原生行动体运行环境](native-environments.md)。

请按[基线方法中的 CLM 安装命令](baselines.md#clm-安装与检索技能)拉取并校验 CLM 源码，再将通过校验的 `clm_source` 目录传给作业构造器。请保持解释器环境安装与源码/任务资产准备相互独立。

## 2. 准备配置档案（Stage a Profile）

档案格式示例见 [AgentENV 配置档案说明](agentenv.md#配置档案profile)。配置档案包含 `benchmark`、`tasks`、`task_manifest`、`template_map`、`owner`、`harbor_version` 与 `assets`；其中 `assets` 条目采用 `dependencies.json` 输出的 `{ "path": ..., "manifest": ... }` 结构，路径可为绝对路径或相对于档案文件的相对路径。

ACM / Spell 使用 Harbor 0.20.0，CLM 使用 Harbor 0.16.1。CLM 仅需挂载 Harbor 资产，而 ACM 还需同时挂载 `mini_swe` 与 `offline_bundle`。生成任务清单时请使用 `digest_tree(path, task_assets=True)` 以保留项目自带的测试/日志固件，生成依赖清单时则使用 `digest_tree(path)`。

QwenClawBench 除转换后的 Harbor 任务外还需配置 `assets.qc_dataset`。使用以下命令转换数据集：

```sh
python3.12 -m harnesses.qwenclawbench.convert \
  --dataset /supplied/qc-v1.1 \
  --manifest /supplied/qc.manifest.json \
  --out /path/to/new/qc-harbor-tasks \
  --image 'your-attested-openclaw-image@sha256:YOUR_VERIFIED_64_HEX_DIGEST'
```

请将镜像占位符替换为真实校验摘要；或者改用 `--prebuilt-template YOUR_KNOWN_OPENCLAW_TEMPLATE` 替代 `--image`（此时会在同级生成 `<out>.templates.json` 映射表并保留任务 Dockerfile 中的 `qwenclaw/openclaw:2026.7.35` 声明，运行时直接使用指定预构建模板而不会拉取或构建镜像）。

请将验证器脚本与评分数据保留在 `tests/` 下，与行动体工作区严格隔离。配置档案检查会对照数据集规范核对工作区内容（含合法的项目测试/日志固件）；评分文件仅在行动体执行结束后才会上传至沙箱。

准备好受信的转换后任务清单以及完整的“任务 ID -> 模板 ID”映射表后，执行检查与准备归档：

```sh
python3.12 scripts/check_native.py --profile /supplied/native-profile.json
python3.12 scripts/prepare_native.py --profile /supplied/native-profile.json --output /path/to/new/stage
```

准备阶段需要设置 `E2B_API_URL`、`E2B_SANDBOX_URL`、`E2B_API_KEY` 以及与档案 `owner` 一致的 `AGENTENV_OWNER`。该命令仅校验并复制本地输入资产，远端模板是否就绪请另行核验。

## 3. 构造并执行作业

```python
from harnesses.native.launch import build_installed_job

plan = build_installed_job(
    profile_path,
    policy="acm",                     # acm | spell | clm
    model="Qwen3.8-27B",              # or Qwen3.6-27B
    job_name=experiment_id,
    jobs_dir=output / "native-jobs",
    harbor_python=native_venv / "bin/python",
    actor_base_url=model_api_base,
    method_config=acm_yaml,            # ACM only
    policy_payload=acm_payload_dir,    # ACM only
    # spell_bundle=..., shim=...,      # SPELL only
    # clm_source=verified_clm_source,   # CLM if not installed
)
```

返回值包含 `job`、`environment`、`argv_prefix` 与 `artifact_contract`。请将 `job` 写入全新的 JSON 配置文件，并同时传入返回的命令参数与环境变量启动进程：

```python
argv = [*plan["argv_prefix"], "--config", str(new_job_json)]
env = {**os.environ, **plan["environment"]}
subprocess.run(argv, env=env, check=True)
```

启动前请在运行环境中加载所需密钥：ACM 使用 `MSWEA_API_KEY`，Spell 与 CLM 使用 `OPENAI_API_KEY`；切勿将 API 密钥或 AgentENV 凭据写入生成的配置文件中。QwenClawBench 评分还需设置 `JUDGE_BASE_URL`、`JUDGE_API_KEY` 与 `JUDGE_MODEL`（生成的配置文件仅写入 `${JUDGE_*}` 占位引用，在验证阶段动态解析）。

ACM 的等价 CLI 命令如下：

```sh
python3.12 -m harnesses.native.launch \
  --profile /path/to/stage/profile.json --policy acm \
  --method-config /path/to/acm.yaml \
  --policy-payload /path/to/acm/payload \
  --model Qwen3.8-27B --actor-base-url https://your-model-backend.example/v1 \
  --job-name q38-qc-acm-a --jobs-dir /path/to/results/native-jobs \
  --harbor-python /path/to/native-venv/bin/python \
  --output /path/to/new/q38-qc-acm-a.json
```

该命令仅写出作业 JSON 并打印启动计划，不会直接拉起 Harbor；实际执行命令为在返回的 `environment` 下运行 `<harbor-python> -m harbor.cli.main run --config <new-job.json>`。

对于 Spell，请将 ACM 专属参数替换为 `--policy spell --spell-bundle /supplied/spell-bundle.tar --shim /supplied/musl_shim`，其已安装行动体类为 `harnesses.native.spell_agent:SpellTBAgent`（自动保留请求/响应文件与轨迹产物）。对于 CLM，请使用 `--policy clm --clm-source /path/to/verified/clm-source` 并搭配 CLM 配置档案与虚拟环境，其行动体类为 `clm_harness.clm_agent.harness:ClmAgent`，Terminal-Bench / QwenClawBench 传输层为 `harnesses.native.agentenv16:ClmAgentEnv`。

内置 ACM YAML 默认设置 `step_limit=100`、温度 0.6、top-p 0.95、输出上限 32768 并开启思考模式（显式传入的 ACM YAML 可覆盖这些参数）。Spell 使用 `depth=100`；CLM 使用 `max_steps=100`、32000 token 上下文预算且上下文编辑轮次不计步，两者的默认采样参数与上述一致。

## 4. 收集与校验结果

Harbor 会将沙箱内的 `/logs/agent` 下载至宿主机 `<trial>/agent`（作业配置将 `include_logs` 与 `exclude_logs` 置空以完整拉取整个目录）。调用 `harnesses.native.results.extract_native_results(jobs, benchmark, policy, expected_ids=...)` 提取结果时强制检查以下产物：

- ACM：`agent/mini-swe-agent.trajectory.json`、`agent/trajectory.json`。
- Spell：请求/响应 JSON、`agent/spell-trace/trace.edn` 以及生成的 `agent/spell-trace/*.spl` 程序（`trace=true`）。
- CLM：`agent/trajectory.json`、`agent/usage.json`、`agent/context_snapshots/turn-*.json`。
- 所有试验：`result.json` 与验证器奖励值；QwenClawBench 还额外要求 `verifier/grading.json` 与 `verifier/transcript.json`。

提取器会校验奖励值合法范围以及 QwenClawBench 评分详情与总奖励的一致性：即使行动体后续抛出异常，只要验证器产出了有效评分仍予以保留，并将行动体异常单独记录；缺失的评分保留为缺失项（gaps），重复试验或缺失必需轨迹文件则会直接报错拒绝。

```sh
python3.12 scripts/check_native.py --profile /path/to/stage/profile.json \
  --jobs /path/to/one-experiment/native-jobs --policy acm \
  --output /path/to/new/native-results.jsonl
```

## 执行环境边界说明

上文所述的原生 Terminal-Bench / QwenClawBench 已安装智能体集成统一选用 AgentENV。宿主机直连 Docker 与 DinD 虽可单独做连通性测试，但仅凭守护进程可访问并不代表基准任务档案、工作区挂载或验证器已通过核验；此外，直接挂载宿主机 `/var/run/docker.sock` 实际调用的是宿主机守护进程而非 DinD。三种执行路径及投产前所需的核验证据详见[执行环境](execution-environments.md)。

## BCP CLM：宿主机 Docker 模式

BrowseComp-Plus 上的 CLM 采用 Harbor 0.16.1 搭配宿主机直连 Docker 与 host 网络模式。作业启动、镜像准备、可选 AgentENV 后端及宿主机侧裁判打分详见 [BrowseComp-Plus CLM](bcp-clm.md)。

```sh
python3.12 -m harnesses.bcp_clm prepare \
  --backend docker \
  --tasks /path/to/canonical/tasks830.jsonl \
  --output /path/to/new/bcp-clm-stage \
  --service-url http://127.0.0.1:18490 --owner your-explicit-owner \
  --harbor-asset /path/to/clm-native-dependencies/harbor \
  --harbor-manifest /path/to/clm-native-dependencies/harbor.manifest.json
export BCP_NATIVE_PROFILE=/path/to/new/bcp-clm-stage/profile.json
```

Python API 提供了 `stage_tasks(...)`、`build_job(...)` 与 `convert_episodes(...)`。准备阶段的后端优先级依次为 `backend=` 参数、`BCP_CLM_BACKEND`，最后默认为 `docker`；构造作业时必须与配置档案记录的后端保持一致。启用 AgentENV 后端需传入 `--backend agentenv --template YOUR_VERIFIED_BCP_TEMPLATE` 及完整的 E2B 连接配置。
