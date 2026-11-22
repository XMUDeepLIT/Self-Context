"""Convert wire requests and responses to internal proxy types."""

from __future__ import annotations

import json
import re
import time
import uuid

from .ptypes import (
    Commit,
    Conversation,
    ProxyRequest,
    Step,
    ToolSpec,
    UpstreamReply,
    Wire,
)

# --------------------------------------------------------------------- inbound


def _text_of(content) -> str:
    """Flatten either a plain string or a list of content blocks into text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for block in content:
            if isinstance(block, str):
                out.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text":
                    out.append(str(block.get("text", "")))
                elif block.get("type") == "tool_result":
                    inner = block.get("content")
                    out.append(
                        inner if isinstance(inner, str) else _text_of(inner)
                    )
        return "\n".join(x for x in out if x)
    return str(content)


def parse_openai_request(body: dict) -> ProxyRequest:
    """Normalize OpenAI messages and declared tools without changing content."""
    messages = list(body.get("messages") or [])
    system_parts = [
        _text_of(m.get("content"))
        for m in messages
        if m.get("role") == "system"
    ]
    tools = []
    for t in body.get("tools") or []:
        fn = (t or {}).get("function") or {}
        if fn.get("name"):
            tools.append(
                ToolSpec(
                    name=fn["name"],
                    description=fn.get("description", "") or "",
                    schema=fn.get("parameters") or {},
                )
            )
    known = {
        "model",
        "messages",
        "tools",
        "stream",
        "max_tokens",
        "temperature",
        "stop",
        "tool_choice",
        "n",
        "user",
        "max_completion_tokens",
        "response_format",
        "stream_options",
    }
    return ProxyRequest(
        raw_body=body,
        oai_tools=list(body.get("tools") or []),
        tool_choice=body.get("tool_choice"),
        wire="openai",
        model=str(body.get("model") or ""),
        system="\n\n".join(p for p in system_parts if p),
        messages=messages,
        tools=tools,
        stream=bool(body.get("stream")),
        max_tokens=body.get("max_tokens") or body.get("max_completion_tokens"),
        temperature=body.get("temperature"),
        stop=list(body.get("stop") or [])
        if not isinstance(body.get("stop"), str)
        else [body["stop"]],
        passthrough_extra={k: v for k, v in body.items() if k not in known},
    )


def parse_anthropic_request(body: dict) -> ProxyRequest:
    """Normalize Anthropic content blocks into the internal request form."""
    messages = list(body.get("messages") or [])
    tools = []
    for t in body.get("tools") or []:
        if (t or {}).get("name"):
            tools.append(
                ToolSpec(
                    name=t["name"],
                    description=t.get("description", "") or "",
                    schema=t.get("input_schema") or {},
                )
            )
    known = {
        "model",
        "messages",
        "tools",
        "stream",
        "max_tokens",
        "temperature",
        "system",
        "stop_sequences",
        "tool_choice",
        "top_p",
        "top_k",
        "metadata",
    }
    oai_tools = [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.schema or {"type": "object", "properties": {}},
            },
        }
        for t in tools
    ]
    return ProxyRequest(
        oai_tools=oai_tools,
        tool_choice=_anthropic_tool_choice(body.get("tool_choice")),
        wire="anthropic",
        model=str(body.get("model") or ""),
        system=_text_of(body.get("system")),
        messages=messages,
        tools=tools,
        stream=bool(body.get("stream")),
        max_tokens=body.get("max_tokens"),
        temperature=body.get("temperature"),
        stop=list(body.get("stop_sequences") or []),
        passthrough_extra={k: v for k, v in body.items() if k not in known},
    )


def _anthropic_tool_choice(tc):
    """Anthropic tool_choice -> OpenAI tool_choice, for the passthrough arm."""
    if not isinstance(tc, dict):
        return None
    kind = tc.get("type")
    if kind == "auto":
        return "auto"
    if kind == "any":
        return "required"
    if kind == "none":
        return "none"
    if kind == "tool" and tc.get("name"):
        return {"type": "function", "function": {"name": tc["name"]}}
    return None


def commit_from_upstream_calls(reply: UpstreamReply) -> Commit:
    """Preserve upstream text and every native tool call."""
    calls = []
    for c in reply.tool_calls or []:
        fn = (c or {}).get("function") or {}
        raw = fn.get("arguments")
        try:
            args = json.loads(raw) if isinstance(raw, str) else (raw or {})
        except (TypeError, ValueError):
            args = (
                raw  # malformed upstream JSON is passed through, not repaired
            )
        calls.append((fn.get("name", ""), args))
    return Commit(text=reply.text or "", calls=calls)


def _args_str(args) -> str:
    return (
        args
        if isinstance(args, str)
        else json.dumps(args or {}, ensure_ascii=False)
    )


def _args_obj(args) -> dict:
    if isinstance(args, dict):
        return args
    try:
        v = json.loads(args)
        return v if isinstance(v, dict) else {"_raw": args}
    except (TypeError, ValueError):
        return {"_raw": args}


_REACT_ACTION = re.compile(
    r"^\s*(?:Action|Tool call)\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE
)


def _render_tool_call(name: str, args) -> str:
    """One-line rendering of a call, used in the graph and the flat history."""
    if isinstance(args, str):
        blob = args.strip() or "{}"
    else:
        blob = json.dumps(args or {}, ensure_ascii=False)
    return f"{name} {blob}"


def conversation_from(req: ProxyRequest) -> Conversation:
    """Recover (action, observation) steps from a linear message list."""
    goal = ""
    steps: list[Step] = []
    pending: list[Step] = []
    dangling: str | None = None

    seen_other = False
    for msg in req.messages:
        role = msg.get("role")
        if role == "system":
            if seen_other:
                text = _text_of(msg.get("content"))
                if text:
                    if not steps and not pending:
                        goal = (goal + "\n\n" if goal else "") + text
                    else:
                        steps.append(Step(action="(system)", observation=text))
            continue
        seen_other = True

        if role == "user":
            text = _text_of(msg.get("content"))
            results = _tool_results(msg)
            if results:
                # Anthropic returns tool results inside a user turn.
                for call_id, result_text in results:
                    matched = next(
                        (s for s in pending if s.tool_call_id == call_id), None
                    )
                    if matched is None:
                        matched = pending[0] if pending else None
                    if matched is not None:
                        matched.observation = result_text
                        pending.remove(matched)
                        steps.append(matched)
                    else:
                        steps.append(
                            Step(
                                action="(unmatched result)",
                                observation=result_text,
                                tool_call_id=call_id,
                            )
                        )
                leftover = _text_of(
                    [
                        b
                        for b in (msg.get("content") or [])
                        if isinstance(b, dict) and b.get("type") == "text"
                    ]
                )
                if leftover and not goal:
                    goal = leftover
                continue
            if pending:  # plain-ReAct observation for the previous action
                step = pending.pop(0)
                step.observation = text
                steps.append(step)
                continue
            if not goal:
                goal = text
            elif text:
                # A fresh instruction mid-conversation. Keep it visible as a
                # step so
                # it is not silently dropped from the rewritten context.
                steps.append(Step(action="(user)", observation=text))
            continue

        if role == "tool":  # OpenAI tool result
            call_id = msg.get("tool_call_id")
            text = _text_of(msg.get("content"))
            matched = next(
                (s for s in pending if s.tool_call_id == call_id), None
            )
            if matched is None:
                matched = pending[0] if pending else None
            if matched is not None:
                matched.observation = text
                pending.remove(matched)
                steps.append(matched)
            else:
                steps.append(
                    Step(
                        action="(unmatched result)",
                        observation=text,
                        tool_call_id=call_id,
                    )
                )
            continue

        if role == "assistant":
            calls = _assistant_calls(msg)
            if calls:
                for call_id, name, args in calls:
                    pending.append(
                        Step(
                            action=_render_tool_call(name, args),
                            observation="",
                            tool_name=name,
                            tool_args=args if isinstance(args, dict) else None,
                            tool_call_id=call_id,
                        )
                    )
                continue
            text = _text_of(msg.get("content")).strip()
            if not text:
                continue
            m = _REACT_ACTION.search(text)
            action = m.group(1).strip() if m else text
            pending.append(Step(action=action, observation=""))
            continue

    if pending:
        dangling = pending[0].action

    return Conversation(
        system=req.system, goal=goal, steps=steps, dangling_action=dangling
    )


def _assistant_calls(msg: dict) -> list[tuple[str | None, str, object]]:
    out: list[tuple[str | None, str, object]] = []
    for c in msg.get("tool_calls") or []:
        fn = (c or {}).get("function") or {}
        if fn.get("name"):
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args or "{}")
                except (TypeError, ValueError):
                    args = fn.get("arguments")
            out.append((c.get("id"), fn["name"], args))
    content = msg.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                out.append(
                    (
                        block.get("id"),
                        block.get("name", ""),
                        block.get("input") or {},
                    )
                )
    return out


def _tool_results(msg: dict) -> list[tuple[str | None, str]]:
    content = msg.get("content")
    if not isinstance(content, list):
        return []
    out = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "tool_result":
            inner = block.get("content")
            out.append(
                (
                    block.get("tool_use_id"),
                    inner if isinstance(inner, str) else _text_of(inner),
                )
            )
    return out


# -------------------------------------------------------------------- outbound

_CALL_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_.\-]*)\s*(\{.*\})?\s*$", re.DOTALL
)


def commit_to_tool_call(
    commit_text: str, tools: list[ToolSpec]
) -> tuple[Commit | None, str]:
    """Turn `<commit>name {json}</commit>` into a validated call."""
    text = (commit_text or "").strip()
    if not text:
        return None, "empty commit"
    fence = re.match(r"^```[a-zA-Z]*\n(.*?)\n?```$", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    text = re.sub(r"</?tool_call>|</?function_call>", "", text).strip()

    by_name = {t.name: t for t in tools}
    m = _CALL_RE.match(text)
    if m:
        name, blob = m.group(1), m.group(2)
    else:
        m2 = re.match(r"\s*([A-Za-z_][A-Za-z0-9_.\-]*)", text)
        brace = text.find("{")
        if not m2 or brace < 0:
            return None, f"no tool call found in {text[:80]!r}"
        name, blob = m2.group(1), text[brace : text.rfind("}") + 1]

    if name not in by_name:
        return None, f"unknown tool {name!r} (declared: {sorted(by_name)[:8]})"
    if not blob and "{" in text:
        # An opening brace with no complete object after it: the arguments were
        # cut
        # off (runaway generation into max_tokens, or an unclosed string).
        # Reporting
        # this as "missing required argument" pointed at the wrong cause.
        return (
            None,
            (
                f"unterminated arguments for {name} "
                f"(truncated?): {text[text.find("{") :][:120]!r}"
            ),
        )

    args: dict = {}
    if blob:
        args = _first_json_object(blob)
        if args is None:
            return (
                None,
                f"arguments for {name} are not valid JSON: {blob[:200]!r}",
            )
    if not isinstance(args, dict):
        return None, f"arguments for {name} must be a JSON object"

    spec = by_name[name]
    missing = [k for k in spec.required if k not in args]
    if missing:
        return None, f"{name} is missing required argument(s): {missing}"

    return Commit(text=text, tool_name=name, tool_args=args), ""


_CALL_SHAPE = re.compile(
    r"^\s*(?:```[a-zA-Z]*\s*)?(?:</?tool_call>\s*)?"
    r"[A-Za-z_][A-Za-z0-9_.\-]*\s*\{",
    re.DOTALL,
)
_PROTOCOL_BLOCKS = re.compile(
    (
        "<(graph|operations)\\b[^>]*>.*?(</\\1>|$)|</?commit>|<node\\b[^>]*/"
        ">|<node\\b[^>]*>.*?</node>"
    ),
    re.DOTALL | re.IGNORECASE,
)


def looks_like_call(text: str) -> bool:
    """`name {json...}` is an attempted tool call; anything else is prose."""
    return bool(_CALL_SHAPE.match(text or ""))


def strip_protocol(text: str) -> str:
    """Remove context protocol blocks from harness-bound text."""
    out = _PROTOCOL_BLOCKS.sub("", text or "")
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def salvage_native_action(text: str) -> str | None:
    """Recover a harness-formatted action outside a commit block."""
    hits = _REACT_ACTION.findall(text or "")
    return hits[-1].strip() if hits else None


def _first_json_object(blob: str):
    """The first complete JSON object in `blob`, ignoring anything after it."""
    start = blob.find("{")
    if start < 0:
        return None
    dec = json.JSONDecoder()
    for candidate in (blob[start:], blob[start:].replace("'", '"')):
        try:
            obj, _ = dec.raw_decode(candidate)
            return obj
        except (TypeError, ValueError):
            continue
    return None


def _new_call_id(wire: Wire) -> str:
    return ("toolu_" if wire == "anthropic" else "call_") + uuid.uuid4().hex[
        :24
    ]


def build_openai_response(
    commit: Commit,
    req: ProxyRequest,
    prompt_tokens: int,
    completion_tokens: int,
) -> dict:
    """Render a completed turn as an OpenAI chat completion."""
    message: dict = {"role": "assistant", "content": None}
    if commit.is_tool_call:
        message["tool_calls"] = [
            {
                "id": _new_call_id("openai"),
                "type": "function",
                "function": {"name": name, "arguments": _args_str(args)},
            }
            for name, args in commit.all_calls
        ]
        if commit.calls and commit.text:
            message["content"] = (
                commit.text
            )  # passthrough: text alongside the calls
        finish = "tool_calls"
    else:
        message["content"] = commit.text
        finish = "stop"
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:24],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "logprobs": None,
                "finish_reason": finish,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def build_anthropic_response(
    commit: Commit,
    req: ProxyRequest,
    prompt_tokens: int,
    completion_tokens: int,
) -> dict:
    """Render a completed turn as an Anthropic message response."""
    if commit.is_tool_call:
        content = (
            [{"type": "text", "text": commit.text}]
            if (commit.calls and commit.text)
            else []
        )
        content += [
            {
                "type": "tool_use",
                "id": _new_call_id("anthropic"),
                "name": name,
                "input": _args_obj(args),
            }
            for name, args in commit.all_calls
        ]
        stop_reason = "tool_use"
    else:
        content = [{"type": "text", "text": commit.text}]
        stop_reason = "end_turn"
    return {
        "id": "msg_" + uuid.uuid4().hex[:24],
        "type": "message",
        "role": "assistant",
        "model": req.model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
        },
    }


def anthropic_to_openai_messages(req: ProxyRequest) -> list[dict]:
    """Convert message blocks while preserving their content."""
    out: list[dict] = []
    if req.system:
        out.append({"role": "system", "content": req.system})
    for msg in req.messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "assistant":
            calls, texts = [], []
            for block in content if isinstance(content, list) else []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text":
                    texts.append(str(block.get("text", "")))
                elif block.get("type") == "tool_use":
                    calls.append(
                        {
                            "id": block.get("id") or _new_call_id("openai"),
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": json.dumps(
                                    block.get("input") or {}, ensure_ascii=False
                                ),
                            },
                        }
                    )
            if isinstance(content, str):
                texts.append(content)
            entry: dict = {
                "role": "assistant",
                "content": "\n".join(t for t in texts if t) or None,
            }
            if calls:
                entry["tool_calls"] = calls
            out.append(entry)
            continue

        results = _tool_results(msg)
        if results:
            for call_id, text in results:
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id or "",
                        "content": text,
                    }
                )
            leftover = "\n".join(
                str(b.get("text", ""))
                for b in (content if isinstance(content, list) else [])
                if isinstance(b, dict) and b.get("type") == "text"
            )
            if leftover.strip():
                out.append({"role": "user", "content": leftover})
            continue

        out.append({"role": role or "user", "content": _text_of(content)})
    return out


def has_mid_system(messages: list[dict]) -> bool:
    """Whether system instructions occur after conversation messages begin."""
    seen_other = False
    for m in messages:
        if m.get("role") == "system":
            if seen_other:
                return True
        else:
            seen_other = True
    return False


def _hoist_systems(messages: list[dict]) -> list[dict]:
    """Keep system messages first and re-role later ones as user turns."""
    out: list[dict] = []
    lead: list[str] = []
    seen_other = False
    for m in messages:
        if m.get("role") == "system":
            text = _text_of(m.get("content"))
            if not seen_other:
                lead.append(text)
            else:
                out.append({"role": "user", "content": f"[system]\n{text}"})
            continue
        seen_other = True
        out.append(m)
    if lead:
        out.insert(
            0, {"role": "system", "content": "\n\n".join(t for t in lead if t)}
        )
    return out


def openai_messages_for_passthrough(req: ProxyRequest) -> list[dict]:
    """Preserve native messages, moving mid-conversation system instructions."""
    if req.wire == "anthropic":
        msgs = anthropic_to_openai_messages(req)
        return _hoist_systems(msgs) if has_mid_system(msgs) else msgs
    # Rewrite only requests containing unsupported mid-conversation system
    # messages.
    return (
        _hoist_systems(req.messages)
        if has_mid_system(req.messages)
        else req.messages
    )


def build_openai_passthrough_response(
    reply: UpstreamReply, req: ProxyRequest
) -> dict:
    """Wrap a raw upstream reply without claiming it was a tool call."""
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:24],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply.text},
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
            "total_tokens": reply.prompt_tokens + reply.completion_tokens,
        },
    }


def assistant_message_for_hash(commit: Commit, wire: Wire) -> dict:
    """Render the assistant turn as the harness will retain it."""
    if commit.is_tool_call:
        with_text = bool(commit.calls and commit.text)
        if wire == "anthropic":
            blocks = (
                [{"type": "text", "text": commit.text}] if with_text else []
            )
            blocks += [
                {"type": "tool_use", "id": "", "name": n, "input": _args_obj(a)}
                for n, a in commit.all_calls
            ]
            return {"role": "assistant", "content": blocks}
        return {
            "role": "assistant",
            "content": commit.text if with_text else None,
            "tool_calls": [
                {
                    "id": "",
                    "type": "function",
                    "function": {"name": n, "arguments": _args_str(a)},
                }
                for n, a in commit.all_calls
            ],
        }
    if wire == "anthropic":
        return {
            "role": "assistant",
            "content": [{"type": "text", "text": commit.text}],
        }
    return {"role": "assistant", "content": commit.text}
