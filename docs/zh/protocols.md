# 消息协议

[English](../protocols.md) | **简体中文**

客户端运行框架（harness）与上游模型提供商（provider）的编解码器可分别独立选择 `openai` 或 `anthropic`。`OpenAICodec` 实现 Chat Completions 协议，`AnthropicCodec` 实现 Messages 协议；全部四种组合共享同一套规范化中间类型（canonical types）。

## 编程接口

```python
from self_context.protocols import codec_for

harness_codec = codec_for("openai")
provider_codec = codec_for("anthropic")
request = harness_codec.decode_request(harness_payload)
provider_payload = provider_codec.encode_request(request)
# Send provider_payload through the transport to obtain provider_reply.
response = provider_codec.decode_response(provider_reply)
harness_reply = harness_codec.encode_response(response)
```

`MessageCodec` 定义了 `decode_request`、`encode_request`、`decode_response` 与 `encode_response` 四个无状态方法。编解码器仅处理完整组装后的 JSON 消息；身份认证、URL 路由、重试、HTTP 状态错误处理、SSE 帧切分与流式分片拼接均由传输层负责。传入编解码器的工具调用参数必须为完整组装后的对象。

## 规范化类型定义

`self_context.protocols.base` 中的核心数据类包括：

- `CanonicalRequest`：模型名、有序消息列表、工具定义、生成长度上限、采样参数、停止词、工具选择策略、并行工具调用开关、流式模式及 `StreamOptions`。
- `Message`：角色、有序内容块列表、可选消息名称，以及源协议内容表示形式（`string`、`list` 或 `null`）。
- `Content`：`kind` 取值为 `text`、`image`、`tool_use`、`tool_result`、`thinking`、`redacted_thinking` 或仅限同协议保留的 `opaque`。`tool_use` 包含 `id`、`name`、解析后的 `arguments` 字典及可选的原始 `arguments_json` 字符串；`tool_result` 包含 `tool_use_id`、字符串或内容块数组形式的 `content` 以及可选的 `is_error`；`thinking` 分别存储推理文本与签名，`redacted_thinking` 存储脱敏载荷数据。
- `Tool`：工具名称、描述、输入 JSON Schema 以及可选的缓存控制标记。
- `CanonicalResponse`：单条助手回复消息、响应 ID、模型名、停止原因与停止序列、`usage`、`choice_extras` 及 `provider_metadata`（可通过 `.message` 直接访问助手消息）。
- `Usage`：包含缓存在内的总输入 token 数、输出 token 数、缓存读取与缓存写入输入 token 数、可选的总 token 数以及可选的推理 token 数。

`Content.kind` 为内部判别字段，具体协议的 `type` 字段由各编码器自行写出。Anthropic 顶层 `system` 会统一归一化为首条系统消息；工具调用统一表示为助手内容块。转换为 Anthropic 请求时，相邻的多条 OpenAI `tool` 结果消息会合并为单个用户轮次；转换为 OpenAI 请求时，混合了普通文本与 `tool_result` 的 Anthropic 用户内容块会按相对顺序拆分为独立的 `tool` 消息与用户文本消息，工具调用 ID 保持原值不变。

## 源字典保真与编辑失效机制

解码后的对象会深拷贝保存一份源协议字典与规范化快照。若对象未经修改且编码回同一源协议，编码器会直接回放源字典，原样保留扩展字段、显式 `null`、缺省未传字段、签名以及工具参数 JSON 的原始空白格式（每次返回独立副本，HTTP 序列化由传输层完成）。一旦对象或其嵌套字段发生修改，快照回放自动失效；未修改的工具参数保留原始 JSON 字符串，修改后的参数则重新序列化。

`source` 与 `extras` 字段负责保存提供商特有数据。同协议编码保留扩展字段与 `opaque` 不透明块；跨协议请求编码则会拒绝未知的提供商专属参数与目标协议无法表示的内容块，请在发送前完成目标请求校验。

## 跨协议映射规则

跨协议原生支持映射的特性包括：普通文本、前导系统指令、函数工具 Schema、并行工具调用开关、工具 ID 与返回结果、受支持的图片格式、采样参数、停止词序列，以及自动/必选/指定名称的工具选择策略（Anthropic 的 `any` 映射为 OpenAI 的 `required`，`disable_parallel_tool_use` 与 `parallel_tool_calls` 互为逻辑取反）。

OpenAI 的 `max_tokens` 或 `max_completion_tokens` 映射为 Anthropic 必填的正整数 `max_tokens`（同时传入两者会被拒绝）。将未设上限的 OpenAI 请求转换为 Anthropic 请求时，必须显式设置 `request.max_tokens`。该映射仅传递数值上限，各提供商针对推理预算的特殊规则仍遵循各自服务端约定。

图片在 OpenAI `image_url` 与 Anthropic URL/Base64 数据源之间双向转换：OpenAI 图片精度 `auto` 可正常转换，显式指定 `high` 或 `low` 在编码为 Anthropic 请求时会被拒绝。

带签名或脱敏的 `thinking` 块仅支持 Anthropic 协议；请求侧缓存控制指令（cache_control）同样要求目标协议支持（OpenAI Chat Completions 无法表示 Anthropic 内容块级或工具级缓存提示）。请尽量在同协议链路保留这些特性，或选用兼容的上游提供商；网关的原生 Anthropic 边车（sidecar）可在上下文自管理流水线前后完整保留并还原它们。

`developer` 角色指令、穿插在对话中段的系统消息、带 `name` 的消息、非函数类内置工具、多候选（`n > 1`）OpenAI 响应、不受支持的图片属性以及提供商专属生成参数需由上层集成策略另行处理，编解码器会直接拒绝目标协议不支持的构造；同协议下的 `opaque` 透传则交由对应上游服务端自行校验。

### 工具结果错误标记（Tool-Result Errors）

显式声明的 `is_error` 布尔标记（无论 `true` 或 `false`）在 OpenAI 工具消息内容中编码为如下保留 JSON 字符串封装：

```json
{"$self_context":"urn:self-context:tool-result:v1","is_error":true,"content":"Original tool output\n"}
```

其中 `content` 完整保留原始字符串或 Anthropic 内容块数组；OpenAI 解码器识别该保留标识符与模式后，会自动还原 `is_error` 标记与原始内容。主动输出该精确封装格式的原生工具默认启用上述语义；普通工具输出字符串则原样保留空白字符与换行符。该封装解码仅作用于工具结果消息。

### 停止原因（Stop Reasons）

OpenAI 的 `stop`、`length` 与 `tool_calls` 分别映射为规范化的 `end_turn`、`max_tokens` 与 `tool_use`；OpenAI 的内容安全过滤（`content_filter`）无对应 Anthropic 映射。Anthropic 特有的停止序列（`stop_sequence`）、轮次暂停（`pause_turn`）与拒答（`refusal`）在编码为 OpenAI 响应时，统一使用 `finish_reason: "stop"` 并附带响应扩展字段：

```json
{"self_context_stop":{"version":1,"stop_reason":"stop_sequence","stop_sequence":"..."}}
```

`pause_turn` 与 `refusal` 填入各自原因并将停止序列置为 `null`；解码回规范化对象时会自动恢复原始停止原因与停止序列。

### 用量统计（Usage）

规范化输入 token 数统一遵循 OpenAI 的“包含式（inclusive）”口径：解码 Anthropic 响应时将未命中缓存输入、缓存读取与缓存写入三者相加作为总输入 token 数；编码为 Anthropic 响应时再从总输入中扣回后两者。OpenAI 缓存读取对应 `prompt_tokens_details.cached_tokens`，缓存写入使用响应扩展字段 `prompt_tokens_details.cache_creation_tokens`（两者均已包含在 `prompt_tokens` 内）。

OpenAI 的 `completion_tokens_details.reasoning_tokens` 与 SGLang 的 `usage.reasoning_tokens` 均映射至 `Usage.reasoning_tokens`（两者并存时优先取 OpenAI 细分字段）。推理 token 是输出 token 的子集，切勿在计算总量时重复累加。转换时可选的 `null` 缓存计数归一化为 `0`，`null` 工具调用列表归一化为空列表；同协议原样回放时仍保留源字典中的 `null`。

## 响应元数据扩展

跨协议诊断信息通过仅限响应侧携带的扩展字段传递：

```json
{
  "self_context_response_metadata": {
    "version": 1,
    "providers": {
      "openai": {
        "envelope": {"metadata": {"weight_version": "default"}},
        "choice": {"matched_stop": 248046, "logprobs": null},
        "message": {"reasoning_content": null},
        "usage": {"reasoning_tokens": 0}
      }
    }
  }
}
```

作用域分为 `envelope`、`choice`、`message`、`usage` 与 `content` 五层；`content` 条目采用从 0 开始的内容块路径（如 `0` 或 `1.content.0`）。所有字段值均保留原始 JSON 类型（例如数值型 `matched_stop` 仍保持整数 token ID，元数据中的推理文本仍留在元数据中）。解码后该扩展存入 `CanonicalResponse.provider_metadata`，而源协议候选级附加信息存入 `choice_extras`；构造后续请求时请勿将这些响应侧诊断字段混入请求参数。

跨协议生成 OpenAI 响应时，相邻的助手文本块会拼接为单个字符串；若源响应缺少创建时间戳，`created` 取桥接编码时刻。源字典原样回放依赖未失效的源快照。

## 流式传输偏好设置

`CanonicalRequest.stream` 记录流式开关；`StreamOptions.include_usage` 以 `True`、`False` 或未指定记录 OpenAI 客户端的用量推送偏好。原生 OpenAI 编码原样保留流式选项；Anthropic 请求编码会省略这一传输偏好，但网关会保留客户端原始偏好以控制向客户端发出的 SSE（非布尔值会被直接拒绝，未知选项字段仅保留在原生扩展中并在跨协议编码时报错）。

缓冲式 OpenAI SSE 仅在请求显式设置 `stream_options.include_usage=true` 时追加末尾独立用量块；Anthropic SSE 始终携带必选用量信息。OpenAI 到 OpenAI 原生透传直接转发上游 SSE，其余路径则先缓冲完整上游响应再输出 SSE，详见[网关指南](gateway.md)。

## 参数校验与错误处理

`ProtocolError` 继承自 `ValueError`，其错误描述不包含任何敏感载荷内容。编解码器校验范围涵盖：JSON 容器类型、合法角色、正整数 token 上限（严格排除布尔值 `bool`）、有限浮点数采样参数、非空工具 ID/名称、字典类型的工具参数、非负用量计数、响应候选基数以及目标协议可表示性；空响应或结构损坏的响应均会立即抛出异常。

JSON Schema 深度校验与整段对话的跨轮工具配对由上层应用负责（编解码器允许传入局部历史片段）；`thinking` 签名密码学核验与远程图片抓取归属上游提供商或集成层；身份认证归属传输层管理，绝不进入规范化消息对象。
