# Terminal-Bench 原生执行指南

[English](../terminal-bench.md) | **简体中文**

请提供 Terminal-Bench 2.1 任务导出目录（89 个任务）、受信的 SHA-256 摘要清单以及完整的预构建模板映射表。评测未指定公开注册表修订号，请直接使用本地提供的任务导出目录而非 `terminal-bench@2.1`。

对于包含 `task/`、`images/` 与 `dependency/` 的原始目录结构，请导出 `task/` 下的全部任务子目录。每个任务均须包含 `instruction.md`、schema-1.1 格式的 `task.toml`、`environment/` 与 `tests/test.sh`。任务运行时环境变量请在启动阶段注入，切勿硬编码进导出目录。请将验证器脚本保存在 `tests/` 下；沙箱传输层会在行动体启动前自动移除镜像内预置的 `/tests`。

请参照 [AgentENV 配置](agentenv.md)准备好 Harbor 0.20.0、mini-swe-agent 2.4.6 及离线运行时包（CLM 在独立虚拟环境中使用 Harbor 0.16.1）。正式运行试验前必须先构建好全部远端沙箱模板。

## 构造已安装智能体作业

完整的依赖导入、环境安装、各策略参数及宿主机结果回收命令详见[原生已安装智能体启动](native-launch.md)。完成离线准备后，在发布根目录下运行：

```sh
python3.12 -m harnesses.native.launch \
  --profile /path/to/stage/profile.json \
  --policy acm --actor-base-url https://your-model-backend.example/v1 \
  --method-config /path/to/policy/native-mini-swe.yaml \
  --policy-payload /path/to/policy/complete-payload \
  --model Qwen3.8-27B \
  --job-name q38-acm-tb-a \
  --jobs-dir /path/to/new-results \
  --output /path/to/new-configs/q38-acm-tb-a.json \
  --harbor-python /path/to/native-venv/bin/python \
  --rounds 1
```

该命令会写出全新的作业 JSON 配置，并打印启动命令及必需的环境变量；请按[原生已安装智能体启动](native-launch.md#3-构造并执行作业)所示将命令与环境变量一并传入执行。启动前请显式导出 AgentENV 连接与 `owner` 变量，以及行动体所需的 `MSWEA_API_KEY`、`OPENAI_BASE_URL`（或 `OPENAI_API_BASE`）与策略运行时变量。切勿在策略 YAML、准备资产或生成的作业 JSON 中写入任何凭据。同时支持 Qwen3.6-27B 与 Qwen3.8-27B。

上层启动 CLI 必须将作业构造器返回的环境变量（`PYTHONPATH`、`AGENTENV_TEMPLATE_MAP`、`NATIVE_MINISWE_SOURCE`、`HARBOR_AGENT_OFFLINE_BUNDLE`、`NATIVE_POLICY_PAYLOAD`）完整注入该子进程，并在需要时使用对应策略包的启动器与显式端点参数先行启动策略桥接服务（策略逻辑本身不属于沙箱传输层）。

运行 Spell 与 CLM 时，请改用[原生已安装智能体启动](native-launch.md)中的行动体专属参数：Spell 使用 `harnesses.native.spell_agent:SpellTBAgent`，CLM 使用 `clm_harness.clm_agent.harness:ClmAgent` 搭配 `harnesses.native.agentenv16:ClmAgentEnv`。每个独立作业均固定 `n_attempts=1`；内置默认参数为步数/深度 100、温度 0.6、top-p 0.95、输出上限 32768 并开启思考模式（ACM 由传入的策略 YAML 控制行动体与采样设置）。

## 可选访客出站代理

部分 Terminal-Bench 任务需要在沙箱内安装系统软件包或下载外部任务输入，这与沙箱能否连通模型网关相互独立。当沙箱无法直连公网时，运维方可以显式为**沙箱内访客命令（guest commands）**单独启用已有的 HTTP 代理：

```sh
export AGENTENV_EGRESS_PROXY='http://operator-proxy.example:3128'
export NATIVE_ADVERTISE_HOST='model-gateway.example'
# Optional replacement of the default bypass list:
# export AGENTENV_EGRESS_NO_PROXY='localhost,127.0.0.1,::1,model-gateway.example'
```

未显式设置 `AGENTENV_EGRESS_PROXY` 时，访客出站代理默认关闭；宿主机的 `HTTP_PROXY`、`HTTPS_PROXY` 与 `NO_PROXY` 不会自动开启沙箱内代理（若需复用宿主机代理地址，请在驱动清理宿主机代理变量之前先将其值赋给 `AGENTENV_EGRESS_PROXY`）。宿主机侧的 AgentENV 控制面客户端仍保持直连。

代理 URL 仅接受 `http` 或 `https` 协议、主机名、可选端口号与可选末尾斜杠；任何携带用户名密码、非根路径、查询参数或片段标识符的 URL 均会被拒绝，且校验报错不会回显敏感 URL 原文。

Harbor 0.20 的 `AgentEnvEnvironment` 与 Harbor 0.16.1 的 `ClmAgentEnv` 两个适配器均会在**清理模板内置环境变量之前**注入一致的默认代理规则：

- `HTTP_PROXY` / `http_proxy` 与 `HTTPS_PROXY` / `https_proxy` 统一设为指定代理地址。
- `NO_PROXY` / `no_proxy` 默认设为 `localhost,127.0.0.1,::1`（若设置了 `NATIVE_ADVERTISE_HOST` 则自动追加该主机名），不会继承宿主机原有的 `NO_PROXY=*`。
- `AGENTENV_EGRESS_NO_PROXY` 可显式覆盖上述绕过列表（支持显式置空或设为 `*`；对于将 `*` 解析为全量绕过的客户端，显式设为 `*` 等效于禁用代理）。
- 强制清空 `ALL_PROXY` / `all_proxy`，防止基础镜像残留的 SOCKS/全局代理配置意外接管流量（即使禁用了模板环境清理亦同样生效）。
- 单条命令显式传入的环境变量优先级最高：仅传入大写或小写别名之一时会自动补齐另一大小写形式；若大小写同时显式传入则原样保留两者，且既不会原地修改调用方传入的字典，也不会污染宿主机进程环境。

上述标准环境变量适用于遵循通用代理约定的工具（如 `apt`、`curl`、Python `urllib`），但并非透明网络隧道——采用自定义网络栈的 Node 客户端或第三方库可能仍需单独配置代理。原有网络安全策略保持不变。

模型访问凭据独立管理，出站代理辅助模块绝不会转发 `MODEL_API_KEY`。调整网络代理配置后请改用全新的运行输出目录。本节配置仅作用于 AgentENV 后端，不影响 BrowseComp-Plus CLM 的宿主机直连 Docker 后端。
