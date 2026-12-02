# 上下文窗口

[English](../context-windows.md) | **简体中文**

| 评测基准 | 模型单次请求窗口上限 |
| --- | --- |
| BrowseComp-Plus | 131,072 tokens |
| Terminal-Bench 2.1 | 262,144 tokens |
| QwenClawBench | 262,144 tokens |

上述上限同时适用于两个 Qwen 基座模型以及全部对比方法与组件消融实验（含请求生成的补全 token 上限）。共享的上游模型推理服务可保持 262144 窗口不变：实验启动器会为每次 BrowseComp-Plus 运行自动启动一个专属的 131072 窗口门控服务（window gate），并将所有行动模型请求（包括直连基线与 Spell）统一路由经过该门控；检索与裁判请求则走各自独立的端点。

注意：`SELF_CONTEXT_WINDOW` 仅配置策略代理内部的预算上限，不会限制直连客户端所访问的上游模型服务器。因此手动运行 BrowseComp-Plus 时，同样需要额外部署一个 131072 token 的模型窗口门控服务。

## 手动启动窗口门控

请先通过 `data` 额外依赖组安装分词器依赖，再指定原始上游模型地址、行动模型分词器目录、空闲端口与私有运行输出目录：

```sh
RELEASE_ROOT="$(python -m self_context.resources)"
RAW_MODEL_BASE_URL=http://model-server:8000/v1
ACTOR_TOKENIZER_DIR="$MODEL_DIR/Qwen3.8-27B-FP8"
BCP_GATE_PORT=18491
RUN_OUTPUT=/path/to/new/run
mkdir -p "$RUN_OUTPUT"
chmod 700 "$RUN_OUTPUT"
python "$RELEASE_ROOT/scripts/serve_window_gate.py" \
  --upstream "$RAW_MODEL_BASE_URL" \
  --tokenizer "$ACTOR_TOKENIZER_DIR" \
  --host 127.0.0.1 --port "$BCP_GATE_PORT" \
  --window 131072 --priority normal --timeout 21600 \
  --trace-full "$RUN_OUTPUT/window-gate-full.jsonl"
```

请务必传入行动模型自身的分词器，切勿混用检索、记账或裁判分词器。门控服务会在打开监听端口前完成分词器加载。上游支持 HTTP 与 HTTPS（HTTPS 默认校验服务端证书），URL 中严禁包含凭据、查询参数或片段标识符。门控会自动转发调用方的 `Authorization` 请求头并设置 `x-router-priority`。

等待 `/health` 就绪后，将面向模型的客户端指向 `http://127.0.0.1:18491/v1`：策略代理（网关）将其原始上游地址设为该门控地址，同时保留自身面向行动体的监听端口；直连客户端直接使用门控地址（`SELF_CONTEXT_MODEL_URL` 使用其 `/chat/completions` 完整路径）。切勿将检索或裁判请求路由经过该门控，也严禁将门控指向自身或串联多层门控。请在启动行动体之前启动门控，并在运行结束后将其关闭。跨网络命名空间访问时请配置可达监听地址与网络访问控制。Terminal-Bench 2.1 与 QwenClawBench 继续直接使用 262144 窗口端点。

## 请求校验与回填策略

- 门控通过体积估算筛选需要精确分词计数的显式上限请求；未指定生成上限或上限为 0 的请求一律触发精确计数。
- 分词计数完整涵盖行动模型对话模板（chat template）、工具定义、生成引导前缀及 `chat_template_kwargs`；同时指定时 `max_completion_tokens` 优先于 `max_tokens`。
- 超出窗口上限的请求在发往上游前即直接返回 HTTP 400。对于未指定或为 0 的补全上限，门控会自动填充为“窗口上限减去已计数的提示词 token 数”。
- 门控在收到响应后会核对上游服务端返回的实际用量：对于自动填充上限的请求，若估算值超出了服务端汇报的真实剩余空间，或因长度截断（`length`）结束且本地估算与服务端计数存在偏差，门控会按精确剩余空间（至少 1 个 token）自动发起一次回填重试请求（refill request）。

## 门控审计轨迹

`--trace-full` 会以追加方式写出通过请求 ID 关联的 JSONL 请求、响应与错误记录（含自动回填重试记录）。消息体同时保存可读 UTF-8 文本与原始字节 Base64，不包含请求头。转发前被拦截拒绝的请求不会产生上游调用；轨迹写入异常不会影响正常响应返回或重试判定。

完整报文记录可能包含敏感任务数据，请严格限制输出目录访问权限，避免将凭据写入消息体，并仅在受控运维网络内暴露 `/health` 端点。
