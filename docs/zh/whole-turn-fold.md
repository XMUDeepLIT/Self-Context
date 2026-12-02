# 历史管理（整轮折叠与展开）

[English](../whole-turn-fold.md) | **简体中文**

Self-Context 同时维护**原生历史**（$H_t$）、**关键历史**（$F_t$）与可编辑**工作图**（$G_t$）。原生历史完整记录每一轮交互 $(h_t, a_t, o_t)$：助手文本内容、工具调用及工具返回结果。行动模型在输出任务动作的同时提出历史管理（$\mathcal{T}$）与图管理（$\mathcal{G}$）操作；Self-Context 先执行这些操作更新 $F_t$ 与 $G_t$，再组装下一轮面向模型的输入上下文 $c_t = F_t \oplus G_t$。

## 整轮可逆折叠（Fold）与按需无损展开（Unfold）

**整轮折叠（`fold`）** 在关键历史 $F_t$ 中将指定的完整交互轮次替换为单条助手摘要消息，隐藏该轮原始助手文本、全部工具调用及其参数以及配对的工具返回结果。折叠占位消息不包含任何可执行的 `tool_calls`；运行框架保留的推理字段（reasoning）也会一并隐藏，而不会残留在摘要旁。

待折叠轮次中的原生工具调用 ID 必须非空、唯一且与工具结果完整配对。初始任务指令、系统提示词、工作图 $G_t$ 以及全局轮次编号均保持不变；包含额外系统（`system`）或开发者（`developer`）指令的轮次不允许被折叠。

折叠摘要说明由行动模型自主填写，长度上限为 400 个字符，无需调用任何外部辅助摘要模型；若模型未提供摘要文本，占位消息会明确标注未提供摘要。

折叠仅修改面向模型的关键历史 $F_t$，绝不篡改运行框架持有的原生历史 $H_t$。**按需无损展开（`unfold`）** 直接从保留的原生历史 $H_t$ 中无损恢复原始交互轮次，无需重新执行外部工具（展开受总上下文窗口预算约束，且要求对应原始历史仍在会话中保留）。

## 离线快速体验

```sh
git clone https://github.com/XMUDeepLIT/Self-Context.git
cd Self-Context
uv sync --locked
uv run --no-sync python quick_start.py
```

该预设脚本在完全离线的环境下直接驱动生产级工作图与整轮历史管理引擎，并输出精确的序列化字符数对比。

### 原生交互轮次与折叠占位符示例

在离线演示的第 2 轮回复中，模型先向工作图新增一条 `finding` 节点，同时在构造下一轮模型请求前将第 1 轮整轮折叠（运行框架侧仍完整保留原生历史）。若后续需要回看第 1 轮原始细节，模型只需在 `<graph>` 块内输出 `<node op="unfold" turns="1"/>` 即可无损恢复：

```text
assistant.content:
<graph>
  <node op="add" id="f2" type="finding" parents="f1" source="archive:vale">Mira Vale was born in Larkspur.</node>
  <node op="fold" turns="1">archive:vale: birthplace Larkspur; retained in f2.</node>
</graph>
assistant.tool_calls:
[{"id":"call_2","type":"function","function":{"name":"retrieve","arguments":"{\"document\": \"archive:larkspur\"}"}}]
next request, folded turn:
{"role":"assistant",
 "content":"[Turn 1 folded by you] archive:vale: birthplace Larkspur; retained in f2. [Original assistant text, reasoning, tool calls and observations hidden. Restore with <node op=\"unfold\" turns=\"1\"/>.]"}
```

## 启动网关

先单独启动上游模型推理服务，再将网关指向该端点：

```sh
uv run --no-sync self-context-gateway \
  --upstream http://127.0.0.1:8000/v1 --model MODEL \
  --tokenizer /path/to/local/tokenizer \
  --log-dir /path/to/new-run/gateway --port 8700
```

网关同样原生支持 Anthropic Messages 协议：指定 `--provider anthropic`、对应 API 根地址与最大输出 token 上限即可。请妥善保管私有凭据，并为每次运行分配全新的专属目录。

## 实验运行与完整性录制校验

配置好站点路径后，先通过 `--dry-run` 检查执行计划再启动正式运行：

```sh
uv run --no-sync self-context run --model qwen38 --benchmark tb21 \
  --method self-context --seed 0 --dry-run
```

网关审计功能会写出包含完整消息体的 `wire/upstream.full.jsonl` 与 `wire/harness.full.jsonl` 归档，完整保存接收字节流、被拒绝响应、重试尝试与传输层错误，并附带字节长度、SHA-256 哈希及显式完整性标记（轻量预览日志不能替代这两份全量归档文件）。

注意：除非客户端主动提交，网关无法观测到最后一轮工具在客户端本地的最终输出，也无法捕获独立裁判进程的通信。因此必须同时独立保留原生基准轨迹、最终客户端历史、验证器输出与裁判评分证据（含失败记录）。仅凭最后一次网关请求成功并不能证明整场实验录制完整；断连前收到的半截前缀也不构成完整响应。

离线校验实验运行产物的录制完整性（不发起任何模型调用）：

```sh
uv run --no-sync self-context check-recording /path/to/run \
  --benchmark tb21 --model qwen38 --method self-context
```

缺失最终客户端历史或验证器产物会被明确判定为失败或覆盖受限。请将全量报文归档保存在受控私有目录并在启动前预留充足磁盘空间。参考哈希与精确录制边界详见[整轮折叠实现溯源](../../benchmarks/configs/provenance/whole-turn-fold.md)，沙箱执行后端准备详见[执行环境](execution-environments.md)。
