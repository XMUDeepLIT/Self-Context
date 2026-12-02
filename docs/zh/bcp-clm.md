# BrowseComp-Plus CLM（BCP CLM）

[English](../bcp-clm.md) | **简体中文**

BCP CLM 默认采用 **Harbor 0.16.1 搭配宿主机直连 Docker 与 host 网络模式**。宿主机通过 LiteLLM 运行 `clm_harness.clm_agent.harness:ClmAgent`；bash 命令与挂载的检索技能在任务容器内执行。AgentENV 可作为 BCP 的可选后端，而当前原生 Terminal-Bench 与 QwenClawBench 集成默认使用 AgentENV。已支持的正式启动路径与宿主机 Docker / DinD 可行性测试之间的区别详见[执行环境](execution-environments.md)。

## 环境依赖

请在独立的 Python 3.12 环境中使用 Harbor 0.16.1 导出资产与拉取的 CLM 源码；源码导入命令见[原生已安装智能体启动](native-launch.md)。Docker 模式需要安装 Docker CLI、Docker Compose 插件并具备目标宿主机守护进程访问权限。这些运行条件由启动器或运维环境提供；任务准备阶段不会安装软件、查询守护进程、构建镜像或创建容器。

```sh
python3.12 scripts/prepare_native.py \
  --harbor-version 0.16.1 \
  --harbor-source /path/to/clm-site-packages \
  --output /path/to/new/clm-native-dependencies

python3.12 -m venv /path/to/clm-venv
/path/to/clm-venv/bin/python -m pip install 'harbor==0.16.1'
/path/to/clm-venv/bin/python -m pip install /path/to/verified/clm-source
```

评测作业会将导入的 Harbor 导出目录前置加入 `PYTHONPATH`。离线环境下请配合完整的本地 wheelhouse 使用 `--no-index --find-links`。

Docker 模式无需模板映射表或 E2B 凭据；必填的 `owner` 仅用于标记运行归属。由于开启了宿主机网络（host networking），语料检索服务与模型端点均可直接使用 `localhost`。

## 任务容器

每个任务容器使用 `python:3.13-slim` 镜像，配额为 1 核 CPU 与 1024 MB 内存。任务 Dockerfile 如下：

```dockerfile
FROM python:3.13-slim
WORKDIR /app
```

任务目录下的 `environment/docker-compose.yaml` 启用宿主机网络：

```yaml
services:
  main:
    network_mode: host
```

请将该配置保留在 Compose 覆盖文件中（Harbor 0.16.1 的环境构造函数不接受 `network_mode` 关键字参数）。当设置 `docker_image="python:3.13-slim"` 且 `force_build=false` 时，Harbor 会直接使用预拉取镜像而不重新构建 Dockerfile；因此不要依赖 Dockerfile 中的 `WORKDIR`，检索技能会将最终答案直接写入绝对路径 `/app/answer.txt`。

`python:3.13-slim` 是可变标签。启动前请在目标守护进程上预先拉取所需镜像，并将解析后的镜像摘要（digest）与运行输入一并留存；任务准备命令不会自动拉取或检查镜像。可选参数 `--runtime-evidence /path/to/read-only-bcp-docker-evidence.json` 可从只读 Docker 报告、BCP 配方或站点配置的 `bcp_clm` 字段中记录镜像与引擎元数据，该参数会自动过滤无关字段且不会改变实际执行镜像引用。

## 准备全部 830 个任务

```sh
python3.12 -m harnesses.bcp_clm prepare \
  --backend docker \
  --tasks /path/to/canonical/tasks830.jsonl \
  --output /path/to/new/bcp-clm-stage \
  --service-url http://127.0.0.1:18490 \
  --owner your-explicit-owner \
  --harbor-asset /path/to/clm-native-dependencies/harbor \
  --harbor-manifest /path/to/clm-native-dependencies/harbor.manifest.json

export BCP_NATIVE_PROFILE=/path/to/new/bcp-clm-stage/profile.json
```

后端选择优先级依次为 `--backend`、`BCP_CLM_BACKEND`，最后默认为 `docker`。生成的准备目录包含仅含问题的行动体任务、答案提取验证器、Dockerfile、宿主机网络 Compose 配置、绑定至指定语料服务 URL 的 shell 技能、校验清单及 `profile.json`。

准备流程会校验标准 830 题集合的核心摘要；标准答案（gold）始终保留在宿主机文件中，仅问题文本会进入行动体指令。

Docker 模式下的离线校验与目录迁移无需设置 E2B 环境变量：

```sh
python3.12 scripts/check_native.py --profile "$BCP_NATIVE_PROFILE" --check-env
python3.12 scripts/prepare_native.py --profile "$BCP_NATIVE_PROFILE" --output /path/to/new/relocated-stage
```

上述命令仅校验本地文件完整性，不检查 Docker 守护进程健康状态或本地镜像是否存在。

## 构造并启动评测作业

```sh
mkdir -p /path/to/new
python3.12 -m harnesses.bcp_clm job \
  --profile "$BCP_NATIVE_PROFILE" --backend docker \
  --model Qwen3.6-27B --job-name q36-bcp-clm-a \
  --jobs-dir /path/to/results/native-jobs \
  --harbor-python /path/to/clm-venv/bin/python \
  --clm-source /path/to/verified/clm-source \
  --actor-base-url http://127.0.0.1:8700/v1 \
  --output /path/to/new/q36-bcp-clm-a.json \
  > /path/to/new/q36-bcp-clm-launch.json
```

该命令会写入全新的作业 JSON，并将完整的启动参数向量与必需的子进程环境变量保存至启动计划文件。请将两者一并传入启动：

```sh
python3.12 - /path/to/new/q36-bcp-clm-launch.json <<'PY'
import json
import os
import subprocess
import sys

with open(sys.argv[1]) as handle:
    plan = json.load(handle)
subprocess.run(plan["argv"], env={**os.environ, **plan["environment"]}, check=True)
PY
```

请按常规方式在运行环境中提供 `OPENAI_API_KEY` 及模型运行参数（生成的作业配置不会内嵌任何密钥），并确保使用目标虚拟环境的 Python 解释器。

生成的原生作业配置包含如下结构：

```json
{
  "n_attempts": 1,
  "datasets": [{"path": "/explicit/stage/tasks"}],
  "environment": {
    "type": "docker",
    "import_path": null,
    "kwargs": {},
    "force_build": false,
    "delete": true
  }
}
```

进行小规模测试时，`--limit 1` 会设置 Harbor 0.16.1 的 `datasets[0].n_tasks=1`；正式评测全部 830 个任务时请省略该参数。`--concurrency` 单独控制并发调度数。作业输出路径必须为全新路径（不得为已存在的符号链接），Harbor 会独立管理每个试验对应的 Compose 项目。

CLM 在该基准上使用 30 个任务步、温度 0、top-p 0.95、关闭思考模式、输出上限 4096、上下文预算 28672、预留空间 2048、`shrink` 编辑门控、超限重试 6 次、持续提示阈值 0.9 以及观测长度上限 60000。上下文编辑轮次不计入任务步数上限，但模型调用总用量统计包含全部物理调用。每个独立作业均固定 `n_attempts=1`。

## Python API

```python
from harnesses.bcp_clm import stage_tasks, build_job, convert_episodes

profile = stage_tasks(tasks830, output / "stage", backend="docker",
    service_url=corpus_url, owner=owner,
    harbor_asset=harbor16_asset, harbor_manifest=harbor16_manifest,
    runtime_evidence=optional_existing_evidence_path)

plan = build_job(profile, backend="docker", model=model,
    job_name=experiment_id, jobs_dir=output / "native-jobs",
    harbor_python=clm_python, actor_base_url=model_api_base,
    clm_source=verified_clm_source,
    # limit=1, concurrency=1,  # only when explicitly selecting a limited run
)
```

将 `plan["job"]` 写入全新的 JSON 文件，并以 `{**os.environ, **plan["environment"]}` 运行 `plan["argv_prefix"] + ["--config", str(job_json)]`。配置档案中记录的后端具有强约束力：若显式传入的参数或 `BCP_CLM_BACKEND` 与档案后端不一致，将直接抛出后端不匹配错误。

## 可选 AgentENV 后端

仅在显式指定时才会启用 AgentENV 后端：

```sh
python3.12 -m harnesses.bcp_clm prepare \
  --backend agentenv --template YOUR_VERIFIED_BCP_TEMPLATE \
  --tasks /path/to/canonical/tasks830.jsonl --output /path/to/new/agentenv-stage \
  --service-url http://your-routable-host:18490 --owner your-explicit-owner \
  --harbor-asset /path/to/clm-native-dependencies/harbor \
  --harbor-manifest /path/to/clm-native-dependencies/harbor.manifest.json
```

AgentENV 模式在运行时需要预验证的 BCP 沙箱模板与 E2B 连接参数，且语料检索服务地址必须可从沙箱内部路由访问。准备脚本不会构建远程模板。Docker 配置档案会拒绝模板参数与模板映射表，而 AgentENV 配置档案则强制要求模板映射表；运行时选择的后端必须与已准备的配置档案严格一致。

## 结果转换与宿主机侧评分

两种后端均完整保留 CLM 轨迹、用量记录与逐轮上下文快照。容器内验证器仅负责将 `/app/answer.txt` 复制到 `verifier/answer.txt`，其 `reward.txt=0` 只是提取占位哨兵，**并非 BrowseComp-Plus 最终得分**。

```sh
python3.12 -m harnesses.bcp_clm convert \
  --jobs /path/to/one-experiment/native-jobs \
  --tasks /path/to/canonical/tasks830.jsonl --model Qwen3.6-27B \
  --output /path/to/new/episodes.jsonl
```

转换命令会校验原生轨迹、用量与答案文件，并仅在宿主机侧关联原始问题与标准答案；单次实验内若存在重复或缺失的试验将被直接拒绝。随后由宿主机侧标准 BCP 裁判流程对导出的 `episodes.jsonl` 统一打分。对于显式限制题数的冒烟运行，上层 API 会向 `convert_episodes` 传入 `expected_ids`，同时宿主机完整标准任务文件仍会执行相同的核心摘要校验。
