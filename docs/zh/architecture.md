# 系统架构

[English](../architecture.md) | **简体中文**

Self-Context 网关将消息协议格式、模型传输层与上下文自管理逻辑清晰解耦。[共享实现与模块边界](code-structure.md)梳理了各公共职责对应的规范模块及各方法的实现边界。

```text
Harness request                         Model service
  OpenAI or Anthropic                    OpenAI or Anthropic
          │                                      ▲
          ▼                                      │
     MessageCodec                           ModelBackend
          │                                      ▲
          └──── gateway ── context core ───────────┘
                    │                    │
                wire records        graph + history state
```

## 消息协议格式

[`MessageCodec`](../../src/self_context/protocols/base.py) 定义了 `decode_request`、`encode_request`、`decode_response` 与 `encode_response` 四个接口。`OpenAICodec` 与 `AnthropicCodec` 将消息、内容块、工具定义、生成参数及元数据映射为统一的规范化类型。

HTTP 端点决定客户端运行框架（harness）格式，提供商配置决定上游模型格式。同协议编码可原样回放源字段与工具参数 JSON 格式；跨协议编码则执行显式字段映射，并拒绝目标协议无法表示的请求特性。详见[消息协议](protocols.md)。

## 模型访问层

[`ModelBackend`](../../src/self_context/providers/base.py) 连接上下文核心引擎与上游模型服务。OpenAI 后端直接委托给上游客户端；Anthropic 后端在协议边界完成转换，并通过边车（sidecar）保留原生内容块与签名。

`ModelTransport` 负责身份认证、连接复用、错误重试与底层传输报文录制。每个网关工厂各自持有会话存储与后端资源生命周期；外部注入的后端实例仍归调用方管理。

## 上下文自管理

`src/self_context/engine` 包含工作图、协议解析器、序列化器、历史构造器与逐轮处理流水线。原生历史 $H_t$ 完整记录每一轮原始交互 $(h_t, a_t, o_t)$。**历史管理** $\mathcal{T}$ 通过整轮可逆折叠（`fold`）与按需无损展开（`unfold`）构造关键历史 $F_t$；**图管理** $\mathcal{G}$ 对工作图 $G_t$ 执行 `add`、`edit`、`link`、`remove` 编辑。下一轮模型输入由关键历史与序列化后的工作图拼接组装而成 ($c_t = F_t \oplus G_t$)。客户端运行框架照常执行原始工具调用，协议适配层与上下文策略彼此独立。

图管理与历史管理的组件消融在同一引擎内通过 `ContextProfile` 同步配置干预提示词与执行掩码，无需覆盖导入路径。实验对比中请将策略、提示词与预算变更保存在相互独立的实验配置中。

## 实验注册与资源隔离

实验注册表唯一标识基座模型、评测基准、对比方法与重复运行种子（seed）；站点配置提供本地路径与服务地址。[`Listener`](../../src/self_context/network.py) 区分宿主机本地探活地址与沙箱内部可达地址（虚拟机内的 `127.0.0.1` 指向该虚拟机自身而非宿主机）。

每次实验启动均独占自身的输出目录与子服务进程。基线集成层各自提供运行时与预算控制参数，所有第三方代码均锁定版本并保留归属声明。服务配置详见[网关指南](gateway.md)，输出记录详见[轨迹与日志](trajectories.md)。
