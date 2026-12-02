# 编解码器 API（Codec API）

[English](API.md) | **简体中文**

```python
from self_context.protocols import codec_for, ProtocolError

codec = codec_for("openai")  # or "anthropic"
```

`codec_for` 返回无状态的 `MessageCodec` 实例：`OpenAICodec` 对应 Chat Completions 协议，`AnthropicCodec` 对应 Messages 协议。客户端运行框架（harness）与上游提供商（provider）的编解码器可独立选择。

| 方法 | 输入 | 输出 |
|---|---|---|
| `decode_request` | `dict` | `CanonicalRequest` |
| `encode_request` | `CanonicalRequest` | `dict` |
| `decode_response` | `dict` | `CanonicalResponse` |
| `encode_response` | `CanonicalResponse` | `dict` |

规范化数据类（canonical dataclasses）定义于 `base.py`。请求对象包含模型名、消息序列、工具定义、生成参数、`stream` 开关以及可选的 `stream_options`；响应对象提供 `messages`、`.message`、`usage`、`stop_reason`、`stop_sequence`、`id` 与 `model`。工具调用位于助手 `Message.content` 中；工具结果使用 `tool_use_id`、嵌套 `content` 以及可选的 `is_error` 标记。

## 集成流程

1. 解码来自运行框架的请求载荷（payload）。
2. 补齐目标协议所需的参数，例如将无上限的 OpenAI 请求转换为 Anthropic 请求时显式设置 `request.max_tokens`。
3. 编码上游提供商请求，并在发送前捕获处理 `ProtocolError`。
4. 通过传输层发送请求，解码完整组装后的上游响应，再编码为运行框架所需的响应格式。

传输层负责身份认证、网络通信、重试、SSE 帧解析以及流式分片状态管理；编解码器仅处理完整消息与已组装完毕的工具参数。请勿在规范化消息数据或审计录制请求头中混入凭据。

## 原生保真与跨协议转换

源字典快照支持同协议原样字典回放（包含扩展字段与显式 `null`）。一旦对规范化对象进行修改，快照回放即失效，修改后的工具参数将重新序列化。跨协议请求编码会拒绝目标协议不支持的外来选项与结构。带签名或脱敏的 `thinking` 块仅支持 Anthropic 协议；Anthropic 请求缓存提示（cache hints）需要兼容的目标提供商，发送前请先完成校验。

显式的工具错误标记 `is_error` 在 OpenAI 工具内容中采用保留封装格式：
`{"$self_context":"urn:self-context:tool-result:v1","is_error":true,"content":...}`。
解码器会自动还原原始字符串或内容块数组及对应错误标记。

规范化输入 token 计数采用包含缓存命中与缓存写入在内的口径：Anthropic 解码时累加上述计数，编码时将其扣回；OpenAI 缓存写入通过 `prompt_tokens_details.cache_creation_tokens` 表示。推理 token（`reasoning_tokens`）属于输出 token 的子集，不额外重复计入总量。

响应扩展字段用于携带可移植的元数据：

- `self_context_stop`：记录协议版本、停止原因与停止序列，可在 OpenAI 响应上保留 Anthropic 的停止序列（`stop_sequence`）、暂停（`pause_turn`）与拒答（`refusal`）原因。
- `self_context_response_metadata`：带版本号的提供商诊断信息，按 `envelope`、`choice`、`message`、`usage` 与 `content` 划分作用域，保留数值型停止 token ID、对数概率、推理附加信息及内容注解的原始类型。

`CanonicalResponse.choice_extras` 与 `.provider_metadata` 保存上述诊断信息；构造后续请求参数时请将响应元数据与请求参数分离。

## 流式传输与错误处理

`StreamOptions.include_usage` 支持 `True`、`False` 或未指定。网关仅在显式设为 `True` 时在缓冲式 OpenAI 流末尾发送独立的用量块。Anthropic 请求编码会忽略这一 OpenAI 传输层偏好，但网关会保留运行框架请求中的该选项以决定 SSE 输出；Anthropic SSE 自身始终包含必选的用量事件。未知的流式选项仅限原生 OpenAI 透传处理，跨协议编码时会直接报错。

`ProtocolError` 继承自 `ValueError`，其错误消息不包含用户载荷内容。编解码器负责校验数据结构与目标协议可表示性；JSON Schema 校验、跨轮次工具调用配对、签名验证与远程图片拉取由上层应用负责。编解码器接受局部历史片段，而 SSE 分片需先由传输层完成组装。

精确字段映射与边界限制请参阅[消息协议](../../../docs/zh/protocols.md)，流式缓冲与 HTTP 错误行为请参阅[网关指南](../../../docs/zh/gateway.md)。
