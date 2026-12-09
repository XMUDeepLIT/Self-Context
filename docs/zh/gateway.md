# 网关与提供商边界

[English](../gateway.md) | **简体中文**

Self-Context 网关同时在 `/v1/chat/completions` 提供 OpenAI Chat Completions 接口，在 `/v1/messages` 提供 Anthropic Messages 接口。上游提供商（provider）与客户端运行框架（harness）端点可独立配置，四种“客户端协议 × 上游提供商”组合全部支持，具体字段映射规则见[消息协议](protocols.md)。

## 启动网关

推荐使用安装后的 CLI 命令直接启动，而无需手动拼装底层引擎环境变量；网关默认启用 `self_context` 模式与完整上下文自管理配置（`SELF_CONTEXT`）。

对接 OpenAI 兼容模型推理服务：

```sh
self-context-gateway --upstream http://127.0.0.1:8000/v1 \
  --model Qwen3.8-27B --provider openai \
  --tokenizer /path/to/models/Qwen/Qwen3.8-27B-FP8 \
  --context-window 131072 --port 8700 --log-dir outputs/gateway-openai
```

对接 Anthropic 上游服务时，请先在私有环境中设置 `MODEL_API_KEY`：

```sh
self-context-gateway --upstream https://api.anthropic.com/v1 \
  --model "$ANTHROPIC_MODEL" --provider anthropic --max-output-tokens 8192 \
  --tokenizer /path/to/actor-tokenizer --port 8700 \
  --log-dir outputs/gateway-anthropic
```

`--upstream`、`--model`、`--tokenizer` 与 `--log-dir` 为必填参数。`--upstream` 必须是以 `/v1` 结尾的 HTTP(S) API 根地址，不得传入具体的补全子路径，也不得在 URL 中包含凭据、查询参数或片段标识符。上游密钥通过 `MODEL_API_KEY` 提供（也可由 `SELF_CONTEXT_UPSTREAM_KEY` 覆盖）。

| 参数 | 默认值与约束 |
|---|---|
| `--provider` | 默认为 `openai`；可选 `anthropic` |
| `--method` | 默认为 `self-context`；可选 `vanilla`、`sla`、`graph-only`、`fold-only`、`flat-xml` |
| `--context-window` | 默认为 `262144`；必须为正整数 |
| `--max-output-tokens` | 正整数回退/安全上限；`anthropic` 提供商必填，`openai` 提供商可选作为上游生成上限 |
| `--no-delivery-guard` | 禁用 `delivery_guard`（`SELF_CONTEXT_DELIVERY_GUARD=0`），原样透传客户端 `max_tokens` |
| `--upstream-stream` | 对 OpenAI 上游启用内部流式拉取与聚合（`SELF_CONTEXT_UPSTREAM_STREAM=1`），避免长思维链回合触发空闲读超时 |
| `--host`, `--port` | 默认为 `127.0.0.1`、`8420`；监听非回环地址时必须设置 `GATEWAY_API_KEY` |
| `--dry-run` | 仅打印解析后的配置，不发起请求、不创建日志目录、不启动监听服务 |
| `--resume` | 仅允许在配置清单一致且原进程已停止的兼容运行目录上断点续写 |

每次全新运行请指定全新的日志目录。运行过程中该目录会生成 `gateway.json`、`trace.jsonl`、`trace.full.jsonl.gz`、`wire/` 与 `sessions.pkl`。断点恢复（`--resume`）要求目录归属当前用户、非符号链接、网关配置清单完全一致且不存在活跃的检查点写入者。CLI 会自动派生上述路径并设置对应的 `ContextProfile`；底层引擎语义参数详见[轨迹与日志](trajectories.md)。

Anthropic 上游要求配置正整数 `SELF_CONTEXT_ANTHROPIC_MAX_TOKENS`（或 `SELF_CONTEXT_MAX_OUTPUT_TOKENS`），作为未显式携带生成上限的内部调用的回退值。对接 OpenAI 上游时，`delivery_guard` 默认刻意放开上游 `max_tokens`，确保 `<graph>` 图操作与推理 token 不会挤占客户端有效交付预算（网关在收到回复后先剥离 `<graph>` 块，再对剩余交付内容按客户端 `max_tokens` 限流）；如需显式设定上游安全上限，可传入 `--max-output-tokens`（导出为 `SELF_CONTEXT_MAX_OUTPUT_TOKENS`），或使用 `--no-delivery-guard`（`SELF_CONTEXT_DELIVERY_GUARD=0`）直接透传客户端上限。单次请求显式指定的上限优先级更高。上游 URL 以 `/v1` 结尾，传输层会自动拼接 `chat/completions` 或 `messages`。

不同客户端 SDK 的 `base_url` 写法略有区别（Anthropic SDK 会自行拼接 `/v1/messages`）：

```python
from openai import OpenAI
from anthropic import Anthropic

openai_client = OpenAI(base_url="http://127.0.0.1:8700/v1", api_key="local-client-key")
anthropic_client = Anthropic(base_url="http://127.0.0.1:8700", api_key="local-client-key")
```

`SELF_CONTEXT_UPSTREAM_TIMEOUT` 默认为 900 秒；`SELF_CONTEXT_UPSTREAM_RETRIES` 默认对连接失败、HTTP 429 与 HTTP 5xx 执行最多 6 次指数退避重试（单次退避上限 60 秒），其余 HTTP 4xx 响应直接原样返回。

Python 进程内集成示例：

```python
from self_context.gateway import GatewayConfig, create_app

app = create_app(GatewayConfig(
    provider="anthropic", base_url="https://api.anthropic.com/v1",
    api_key="…", model="…", max_tokens=8192,
    default_mode="self_context", audit_dir="logs/wire",
))
```

## 身份认证与资源归属

设置 `GATEWAY_API_KEY` 或 `GatewayConfig(gateway_api_key=...)` 可强制要求客户端运行框架鉴权：OpenAI 客户端发送 `Authorization: Bearer ...`，Anthropic 客户端发送 `x-api-key` 或 Bearer 令牌。凭据无效时网关会在解析请求体之前直接返回符合对应协议格式的 HTTP 401。`/health` 保持公开访问；启用鉴权后 `/v1/models` 与 `/self-context/stats` 均需携带有效凭据。

网关入站密钥与上游提供商密钥完全分离；配置对象的 `repr` 字符串与本地审计请求头均会自动剔除敏感凭据。每个应用工厂独占自身的会话存储、录制器与上游客户端，并在 ASGI 生命周期结束时自动关闭自建资源。外部显式注入的 `backend=` 仍由调用方自行管理；`transport=` 支持注入自定义 HTTPX 传输实例。

## 会话路由与检查点持久化

模式选择优先级依次为：模型名 `+mode` 后缀 > 请求头 `X-Self-Context-Mode` > 环境变量 `SELF_CONTEXT_MODE`。会话标识请求头依次支持 `X-Self-Context-Session`、`X-Self-Context-Episode` 与 `X-Session-ID`。

`SELF_CONTEXT_SESSION_FILE` 指定本地 pickle 检查点文件路径（未设置时回退至 `SELF_CONTEXT_TRACE + ".sessions.pkl"`；若两者均未设置则禁用检查点持久化）。网关在启动时自动恢复历史会话状态，运行期间默认每 60 秒异步保存一次，并在优雅停机时执行最终保存。Python 配置接口对应 `session_file` 与 `snapshot_interval`，环境变量工厂则读取 `SELF_CONTEXT_SESSION_SNAPSHOT_INTERVAL`。

检查点完整保存工作图版本历史、已折叠轮次与摘要说明、响应还原状态以及会话索引。多写者之间通过归属标记、应用令牌与文件锁（`fcntl`）协调并发；落盘操作在请求事件循环之外异步执行，停机前会等待在途写入完成后再写最终快照。`/self-context/stats` 暴露检查点写入计数与错误信息；若受信检查点文件损坏，网关会记录错误并继续正常服务新会话。

Anthropic 原生回复绑定保存在旁路文件 `<session_file>.anthropic.json` 中，并通过 SHA-256 与主 pickle 检查点配对校验，用于持久化原生内容块与思维链签名。检查点文件权限固定为 `0600`，临时写入文件使用权限为 `0700` 的私有目录。

**安全提示：请仅加载本地受信检查点，`pickle` 反序列化可执行任意 Python 代码。** 缓存目录与文件必须归属当前运行 UID、不得为符号链接，且禁止组用户或其他用户写权限（目录权限建议使用 `0700` 或 `0755`）；不安全的目录权限会在启动阶段直接报错退出。检查点仅限本地文件恢复，网关不提供任何 HTTP 检查点上传接口。请将检查点视为敏感任务数据妥善保护。

## 协议处理细节

OpenAI 后端复用核心上游客户端处理对话、原始载荷与流式请求。原生 Anthropic 后端完整保留 `thinking` 与签名、工具调用 ID 与错误标记、缓存控制指令（cache directives）以及生成采样参数。在激活 Self-Context 时，请求级 `NativeSidecar` 向核心引擎提供规范化对话视图，并在发往上游前自动还原原生协议字段；当客户端回传的工具调用在 ID、名称与输入参数上完全匹配时，会话绑定的回复块还可还原被客户端省略的历史 `thinking` 块（仅作用于未折叠保留轮次）。

引擎流水线负责组装下一轮输入上下文 $c_t = F_t \oplus G_t$、执行图管理与历史管理操作，并提取返回给运行框架的任务动作；Anthropic 输出会将该动作与提供商返回的不透明块合并。输入 token 统计采用包含未命中缓存输入、缓存读取与缓存写入在内的统一口径。

跨协议转换在转发前即完成可表示性校验：带签名或脱敏的 `thinking`、缓存指令、外来生成参数以及不兼容的工具/推理策略若无法在目标协议表示，将直接返回 HTTP 400。工具错误标记在 OpenAI 工具消息中采用带版本号的 JSON 封装，缓存写入计数与特殊停止原因则通过响应扩展字段承载，详见[消息协议](protocols.md)。

上游提供商返回的 HTTP 错误会保留原始状态码并包装为不含敏感内容的通用协议错误体；连接失败或非法 JSON 统一返回 HTTP 502。对外公开错误消息绝不回显上游错误体、提示词或凭据，而本地底层传输日志会完整保留失败响应体以供排查。若上游响应在协议转换阶段失败，网关会记录本地日志并直接返回错误，不会重复触发模型生成。

## 流式传输（Streaming）

OpenAI 到 OpenAI 的原生透传模式直接转发上游 SSE 字节流，同时增量累积消息片段以用于会话前缀匹配与用量统计：HTTP 状态错误在发出响应头之前拦截；客户端断开连接会立即关闭上游响应；未完成的半截流会被标记为不完整且不注册到已完成对话前缀索引中；响应头发出后的读取异常会转换为安全的 OpenAI SSE 错误事件。

启用上下文自管理策略的流式请求及其他跨协议组合会先缓冲完整的上游响应并完成 `<graph>` 剥离与交付校验，再向客户端发出符合目标协议规范的 SSE 事件流：OpenAI SSE 依次发出角色、文本、工具调用、结束原因与 `[DONE]`（仅当请求显式声明 `stream_options.include_usage=true` 时才额外追加末尾独立用量块）；Anthropic SSE 则发出完整的用量、消息、内容块、工具输入、`thinking` 与签名事件。短耗时缓冲阶段若发生上游错误，会在启动 SSE 之前直接返回对应 HTTP 状态码；当缓冲 `stream=true` 回合耗时超过 `SELF_CONTEXT_SSE_KEEPALIVE`（默认 `15` 秒，设为 `0` 可关闭）时，网关会周期性发送标准 `: keepalive` SSE 注释心跳帧直至生成完成，防止客户端 SDK 或反向代理触发空闲读超时。对接长思维链推理模型时，可同时开启 `--upstream-stream`（`SELF_CONTEXT_UPSTREAM_STREAM=1`），使网关到上游段也在内部按流式分片接收后再聚合剥离 `<graph>`。

## 报文录制与可观测性

- `SELF_CONTEXT_TRACE`：包含截断预览的逐轮轻量摘要日志。
- `SELF_CONTEXT_TRACE_FULL`：gzip 压缩的完整 JSONL 轨迹文件；字段定义与半截流处理规则见[轨迹与日志](trajectories.md)。
- `SELF_CONTEXT_AUDIT_DIR/audit.jsonl`：客户端运行框架侧的完整请求与响应（原生 OpenAI 流式透传时记录发出的 SSE）。
- `SELF_CONTEXT_AUDIT_DIR/provider-wire.jsonl`：发往上游提供商的每一次物理 HTTP 尝试（含重试与失败）。`request_bytes_base64` 与 `response_bytes_base64` 保存原始传输字节（含压缩或非 UTF-8 数据），`request` / `response` 字段提供可读文本视图；中途取消的流式请求会保留已接收前缀与中断标记。

`SELF_CONTEXT_AUDIT_DIR` 与 `SELF_CONTEXT_TRACE_FULL` 相互独立启用。所有录制文件均已剔除鉴权请求头以及 URL 中的查询串与用户信息，但请求体与响应体本身可能包含敏感任务内容，请严格保护录制目录权限。`/health`、`/v1/models` 与 `/self-context/stats` 分别提供健康探针、模型列表与运行计数查询。
