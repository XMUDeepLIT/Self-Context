"""Offline tests for independent harness/provider message format conversion."""

from copy import deepcopy

import pytest

from self_context.protocols import (
    AnthropicCodec,
    CanonicalRequest,
    CanonicalResponse,
    Content,
    Message,
    MessageCodec,
    OpenAICodec,
    ProtocolError,
    Usage,
    codec_for,
)


def request(protocol):
    calls = [
        {
            "id": "call_a",
            "type": "function",
            "function": {"name": "read", "arguments": '{ "path": "a" }'},
        },
        {
            "id": "call_b",
            "type": "function",
            "function": {"name": "read", "arguments": '{"path":"b"}'},
        },
    ]
    if protocol == "openai":
        return {
            "model": "test-model",
            "max_tokens": 123,
            "temperature": 0.4,
            "top_p": 0.9,
            "stop": ["END"],
            "stream": False,
            "parallel_tool_calls": True,
            "tool_choice": {"type": "function", "function": {"name": "read"}},
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read",
                        "description": "Read a file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                        },
                    },
                }
            ],
            "messages": [
                {"role": "system", "content": "  Keep system bytes.\n"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect these"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,YQ=="},
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": "Reading",
                    "tool_calls": calls,
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_a",
                    "content": "first\n",
                },
                {"role": "tool", "tool_call_id": "call_b", "content": "second"},
                {"role": "assistant", "content": "Done"},
            ],
        }
    return {
        "model": "test-model",
        "max_tokens": 123,
        "temperature": 0.4,
        "top_p": 0.9,
        "stop_sequences": ["END"],
        "stream": False,
        "system": "  Keep system bytes.\n",
        "tool_choice": {
            "type": "tool",
            "name": "read",
            "disable_parallel_tool_use": False,
        },
        "tools": [
            {
                "name": "read",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect these"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "YQ==",
                        },
                    },
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Reading"},
                    {
                        "type": "tool_use",
                        "id": "call_a",
                        "name": "read",
                        "input": {"path": "a"},
                    },
                    {
                        "type": "tool_use",
                        "id": "call_b",
                        "name": "read",
                        "input": {"path": "b"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_a",
                        "content": "first\n",
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_b",
                        "content": "second",
                    },
                ],
            },
            {"role": "assistant", "content": "Done"},
        ],
    }


def response(protocol, reason="tool_use"):
    if protocol == "openai":
        wire_reason = {
            "tool_use": "tool_calls",
            "end_turn": "stop",
            "max_tokens": "length",
        }[reason]
        return {
            "id": "reply_a",
            "object": "chat.completion",
            "created": 12345,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Reading",
                        "tool_calls": [
                            {
                                "id": "call_a",
                                "type": "function",
                                "function": {
                                    "name": "read",
                                    "arguments": '{ "path": "a" }',
                                },
                            }
                        ],
                    },
                    "finish_reason": wire_reason,
                }
            ],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 7,
                "total_tokens": 27,
                "prompt_tokens_details": {"cached_tokens": 8},
            },
        }
    return {
        "id": "reply_a",
        "type": "message",
        "role": "assistant",
        "model": "test-model",
        "content": [
            {"type": "text", "text": "Reading"},
            {
                "type": "tool_use",
                "id": "call_a",
                "name": "read",
                "input": {"path": "a"},
            },
        ],
        "stop_reason": reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 12,
            "output_tokens": 7,
            "cache_read_input_tokens": 8,
            "cache_creation_input_tokens": 0,
        },
    }


def logical_content(req):
    """Compare actual prompt/tool data, independent of wire turn segmentation."""
    data = []
    for message in req.messages:
        for block in message.content:
            if block.kind == "text":
                data.append((message.role, "text", block.text))
            elif block.kind == "image":
                data.append((message.role, "image"))
            elif block.kind == "tool_use":
                data.append(
                    ("assistant", "call", block.id, block.name, block.arguments)
                )
            elif block.kind == "tool_result":
                content = block.content
                if isinstance(content, list):
                    content = "".join(b.text for b in content)
                data.append(("tool", "result", block.tool_use_id, content))
    return data


@pytest.mark.parametrize("source", ["openai", "anthropic"])
@pytest.mark.parametrize("target", ["openai", "anthropic"])
def test_four_request_paths_full_parallel_tool_cycle(source, target):
    decoder, encoder = codec_for(source), codec_for(target)
    payload = request(source)
    canonical = decoder.decode_request(payload)
    converted = encoder.encode_request(canonical)
    restored = encoder.decode_request(converted)
    assert logical_content(restored) == logical_content(canonical)
    assert restored.max_tokens == 123
    assert restored.stop == ["END"]
    assert restored.tools[0].input_schema == canonical.tools[0].input_schema
    assert restored.tool_choice == {"type": "tool", "name": "read"}
    assert restored.parallel_tool_calls is True
    assert decoder.encode_request(canonical) == payload
    if source == target:
        assert converted == payload


@pytest.mark.parametrize("source", ["openai", "anthropic"])
@pytest.mark.parametrize("target", ["openai", "anthropic"])
@pytest.mark.parametrize("reason", ["tool_use", "end_turn", "max_tokens"])
def test_four_response_paths_usage_ids_and_finish(source, target, reason):
    payload = response(source, reason)
    decoder, encoder = codec_for(source), codec_for(target)
    canonical = decoder.decode_response(payload)
    restored = encoder.decode_response(encoder.encode_response(canonical))
    assert logical_content(restored) == logical_content(canonical)
    assert restored.id == "reply_a"
    assert restored.model == "test-model"
    assert restored.stop_reason == reason
    assert restored.usage.input_tokens == 20
    assert restored.usage.output_tokens == 7
    assert restored.usage.cache_read_input_tokens == 8
    assert decoder.encode_response(canonical) == payload


def test_real_abstract_interface_and_independent_factory():
    with pytest.raises(TypeError):
        MessageCodec()
    assert isinstance(codec_for("openai"), OpenAICodec)
    assert isinstance(codec_for("anthropic"), AnthropicCodec)
    assert codec_for("openai") is not codec_for("openai")
    with pytest.raises(ProtocolError):
        codec_for("responses")


def test_same_wire_preserves_unknown_fields_spacing_and_copy_isolation():
    wire = request("openai")
    wire.update(seed=7, metadata={"private": [1, 2]}, presence_penalty=0.2)
    wire["messages"][2]["tool_calls"][0]["function"]["strict_extra"] = "opaque"
    codec = codec_for("openai")
    canonical = codec.decode_request(wire)
    expected = deepcopy(wire)
    wire["metadata"]["private"].append(3)
    canonical_out = codec.encode_request(canonical)
    assert canonical_out == expected
    canonical_out["metadata"]["private"].append(4)
    assert codec.encode_request(canonical) == expected
    assert canonical.extras["metadata"] == {"private": [1, 2]}
    with pytest.raises(ProtocolError, match="Provider-specific"):
        codec_for("anthropic").encode_request(canonical)


def test_modification_invalidates_raw_replay_but_keeps_original_json_spacing():
    codec = codec_for("openai")
    canonical = codec.decode_request(request("openai"))
    canonical.max_tokens = 321
    wire = codec.encode_request(canonical)
    assert wire["max_tokens"] == 321
    assert (
        wire["messages"][2]["tool_calls"][0]["function"]["arguments"]
        == '{ "path": "a" }'
    )
    canonical.messages[2].content[1].arguments["path"] = "changed"
    assert (
        "changed"
        in codec.encode_request(canonical)["messages"][2]["tool_calls"][0][
            "function"
        ]["arguments"]
    )


@pytest.mark.parametrize("kind", ["thinking", "redacted_thinking"])
def test_signed_thinking_roundtrips_without_inventing_openai_support(kind):
    wire = response("anthropic")
    block = (
        {
            "type": "thinking",
            "thinking": "analysis",
            "signature": "signed-token",
        }
        if kind == "thinking"
        else {"type": kind, "data": "redacted-token"}
    )
    wire["content"].insert(0, block)
    codec = codec_for("anthropic")
    canonical = codec.decode_response(wire)
    assert codec.encode_response(canonical) == wire
    canonical.model = "another"
    assert codec.encode_response(canonical)["content"][0] == block
    with pytest.raises(ProtocolError):
        codec_for("openai").encode_response(canonical)
    assert "signed-token" not in str(
        ProtocolError("Content cannot be represented")
    )


def test_tool_result_error_and_cache_control_are_not_silently_dropped():
    wire = request("anthropic")
    wire["messages"][2]["content"][0]["is_error"] = True
    wire["system"] = [
        {
            "type": "text",
            "text": "Keep",
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }
    ]
    codec = codec_for("anthropic")
    canonical = codec.decode_request(wire)
    assert codec.encode_request(canonical) == wire
    canonical.model = "another"
    encoded = codec.encode_request(canonical)
    assert encoded["messages"][2]["content"][0]["is_error"] is True
    assert encoded["system"][0]["cache_control"]["ttl"] == "1h"
    with pytest.raises(ProtocolError):
        codec_for("openai").encode_request(canonical)
    # Check error metadata independently of cache control.
    canonical.messages[0].content[0].cache_control = None
    portable = codec_for("openai").encode_request(canonical)
    restored = codec_for("openai").decode_request(portable)
    assert restored.messages[3].content[0].is_error is True


def test_cache_creation_accounting_and_portable_openai_output():
    wire = response("anthropic")
    wire["usage"].update(
        input_tokens=12,
        cache_read_input_tokens=8,
        cache_creation_input_tokens=3,
    )
    codec = codec_for("anthropic")
    canonical = codec.decode_response(wire)
    assert canonical.usage.input_tokens == 23
    canonical.model = "another"
    assert codec.encode_response(canonical)["usage"] == wire["usage"]
    portable = codec_for("openai").encode_response(canonical)
    assert (
        portable["usage"]["prompt_tokens_details"]["cache_creation_tokens"] == 3
    )
    restored = codec_for("openai").decode_response(portable)
    assert restored.usage.input_tokens == 23
    assert codec.encode_response(restored)["usage"] == wire["usage"]


@pytest.mark.parametrize(
    "choice",
    [
        "auto",
        "none",
        "required",
        {"type": "function", "function": {"name": "read"}},
    ],
)
def test_tool_choice_cross_wire(choice):
    wire = request("openai")
    wire["tool_choice"] = choice
    canonical = codec_for("openai").decode_request(wire)
    anth = codec_for("anthropic").encode_request(canonical)
    oai = codec_for("openai").encode_request(
        codec_for("anthropic").decode_request(anth)
    )
    assert oai["tool_choice"] == choice
    assert oai["parallel_tool_calls"] is True


@pytest.mark.parametrize("limit", [0, -1, True, 1.2, "12"])
@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_invalid_token_limits(limit, protocol):
    wire = request(protocol)
    wire["max_tokens"] = limit
    with pytest.raises(ProtocolError):
        codec_for(protocol).decode_request(wire)


def test_missing_limit_and_max_completion_tokens():
    wire = request("openai")
    wire["max_completion_tokens"] = wire.pop("max_tokens")
    codec = codec_for("openai")
    canonical = codec.decode_request(wire)
    assert codec.encode_request(canonical) == wire
    assert codec_for("anthropic").encode_request(canonical)["max_tokens"] == 123
    del wire["max_completion_tokens"]
    canonical = codec.decode_request(wire)
    with pytest.raises(ProtocolError, match="requires a positive"):
        codec_for("anthropic").encode_request(canonical)
    canonical.max_tokens = 256
    assert codec_for("anthropic").encode_request(canonical)["max_tokens"] == 256
    wire.update(max_tokens=1, max_completion_tokens=2)
    with pytest.raises(ProtocolError, match="Ambiguous"):
        codec.decode_request(wire)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {"choices": [{"message": None}]},
        {"choices": [{"message": {"role": "assistant", "content": None}}]},
        {"choices": [{"message": {"role": "assistant", "content": []}}]},
    ],
)
def test_malformed_openai_response(payload):
    with pytest.raises(ProtocolError):
        codec_for("openai").decode_response(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"role": "assistant", "content": []},
        {"role": "assistant", "content": None},
        {"role": "user", "content": "text"},
    ],
)
def test_malformed_anthropic_response(payload):
    with pytest.raises(ProtocolError):
        codec_for("anthropic").decode_response(payload)


def test_invalid_arguments_and_missing_tool_ids_have_safe_errors():
    wire = request("openai")
    call = wire["messages"][2]["tool_calls"][0]
    call["function"]["arguments"] = "SECRET invalid JSON"
    with pytest.raises(ProtocolError) as exc:
        codec_for("openai").decode_request(wire)
    assert "SECRET" not in str(exc.value)
    call["function"]["arguments"] = "[]"
    with pytest.raises(ProtocolError):
        codec_for("openai").decode_request(wire)
    call["function"]["arguments"] = "{}"
    del call["id"]
    with pytest.raises(ProtocolError):
        codec_for("openai").decode_request(wire)


def test_multiple_choices_are_not_silently_selected():
    wire = response("openai")
    wire["choices"].append(deepcopy(wire["choices"][0]))
    with pytest.raises(ProtocolError, match="selection policy"):
        codec_for("openai").decode_response(wire)


def test_interleaved_system_and_developer_roles_are_not_rewritten():
    codec = codec_for("openai")
    for role, position in [("developer", 0), ("system", 2)]:
        wire = request("openai")
        wire["messages"].insert(
            position, {"role": role, "content": "instruction"}
        )
        canonical = codec.decode_request(wire)
        assert codec.encode_request(canonical) == wire
        with pytest.raises(ProtocolError):
            codec_for("anthropic").encode_request(canonical)


def test_unknown_content_and_tool_fields_are_source_only():
    wire = request("openai")
    wire["messages"][1]["content"].append(
        {
            "type": "input_audio",
            "input_audio": {"data": "opaque", "format": "wav"},
        }
    )
    wire["tools"][0]["function"]["strict"] = True
    canonical = codec_for("openai").decode_request(wire)
    assert codec_for("openai").encode_request(canonical) == wire
    with pytest.raises(ProtocolError):
        codec_for("anthropic").encode_request(canonical)


def test_url_images_and_detail_validation():
    wire = request("openai")
    wire["messages"][1]["content"][1]["image_url"] = {
        "url": "https://example.test/image.png"
    }
    canonical = codec_for("openai").decode_request(wire)
    anth = codec_for("anthropic").encode_request(canonical)
    assert anth["messages"][0]["content"][1]["source"] == {
        "type": "url",
        "url": "https://example.test/image.png",
    }
    canonical.messages[1].content[1].image["detail"] = "high"
    with pytest.raises(ProtocolError, match="image detail"):
        codec_for("anthropic").encode_request(canonical)


def test_mixed_user_text_and_tool_results_preserve_block_order():
    wire = request("anthropic")
    blocks = wire["messages"][2]["content"]
    blocks.insert(1, {"type": "text", "text": "Between results"})
    canonical = codec_for("anthropic").decode_request(wire)
    converted = codec_for("openai").encode_request(canonical)
    assert logical_content(
        codec_for("openai").decode_request(converted)
    ) == logical_content(canonical)


def test_usage_details_do_not_disappear_in_cross_conversion():
    wire = response("openai")
    wire["usage"]["completion_tokens_details"] = {"reasoning_tokens": 3}
    canonical = codec_for("openai").decode_response(wire)
    assert codec_for("openai").encode_response(canonical) == wire
    converted = codec_for("anthropic").encode_response(canonical)
    metadata = converted["self_context_response_metadata"]["providers"][
        "openai"
    ]
    assert (
        metadata["usage"]["completion_tokens_details"]["reasoning_tokens"] == 3
    )
    assert (
        codec_for("anthropic").decode_response(converted).usage.reasoning_tokens
        == 3
    )


def test_fresh_canonical_messages_are_encodable():
    request = CanonicalRequest(
        model="test",
        messages=[Message(role="user", content=[Content(text="Hello")])],
        max_tokens=4,
    )
    for protocol in ("openai", "anthropic"):
        codec = codec_for(protocol)
        assert (
            codec.decode_request(codec.encode_request(request)).max_tokens == 4
        )
        reply = CanonicalResponse(
            messages=[Message(role="assistant", content=[Content(text="Hi")])],
            usage=Usage(input_tokens=1, output_tokens=1),
            stop_reason="end_turn",
        )
        assert (
            codec.decode_response(codec.encode_response(reply))
            .message.content[0]
            .text
            == "Hi"
        )


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_empty_text_response_is_not_a_completed_answer(protocol):
    wire = response(protocol)
    if protocol == "openai":
        wire["choices"][0]["message"] = {"role": "assistant", "content": ""}
    else:
        wire["content"] = [{"type": "text", "text": ""}]
    with pytest.raises(ProtocolError, match="nonempty"):
        codec_for(protocol).decode_response(wire)


def test_stop_sequence_response_uses_explicit_portable_extension():
    wire = response("anthropic")
    wire.update(stop_reason="stop_sequence", stop_sequence="END")
    canonical = codec_for("anthropic").decode_response(wire)
    assert codec_for("anthropic").encode_response(canonical) == wire
    portable = codec_for("openai").encode_response(canonical)
    assert portable["choices"][0]["finish_reason"] == "stop"
    restored = codec_for("openai").decode_response(portable)
    assert restored.stop_sequence == "END"
    assert (
        codec_for("anthropic").encode_response(restored)["stop_sequence"]
        == "END"
    )


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_malformed_enum_values_raise_payload_safe_protocol_errors(protocol):
    wire = response(protocol)
    if protocol == "openai":
        wire["choices"][0]["finish_reason"] = ["SECRET"]
    else:
        wire["stop_reason"] = {"SECRET": "value"}
    with pytest.raises(ProtocolError) as exc:
        codec_for(protocol).decode_response(wire)
    assert "SECRET" not in str(exc.value)


def test_anthropic_assistant_response_cannot_contain_tool_results():
    wire = response("anthropic")
    wire["content"] = [
        {"type": "tool_result", "tool_use_id": "a", "content": "result"}
    ]
    with pytest.raises(ProtocolError, match="user message"):
        codec_for("anthropic").decode_response(wire)


def test_text_after_anthropic_tool_call_is_not_silently_reordered():
    wire = response("anthropic")
    wire["content"].append({"type": "text", "text": "After the call"})
    canonical = codec_for("anthropic").decode_response(wire)
    assert codec_for("anthropic").encode_response(canonical) == wire
    with pytest.raises(ProtocolError, match="content after"):
        codec_for("openai").encode_response(canonical)


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_malformed_image_sources_fail_before_encoding(protocol):
    wire = request(protocol)
    if protocol == "openai":
        wire["messages"][1]["content"][1]["image_url"] = {"url": None}
    else:
        wire["messages"][0]["content"][1]["source"] = {
            "type": "base64",
            "media_type": "image/png",
            "data": None,
        }
    with pytest.raises(ProtocolError):
        codec_for(protocol).decode_request(wire)


@pytest.mark.parametrize(
    "arguments", ['{"x":NaN}', '{"x":Infinity}', '{"x":1,"x":2}']
)
def test_non_json_or_ambiguous_arguments_are_rejected(arguments):
    wire = request("openai")
    wire["messages"][2]["tool_calls"][0]["function"]["arguments"] = arguments
    with pytest.raises(ProtocolError):
        codec_for("openai").decode_request(wire)


@pytest.mark.parametrize("error", [False, True])
@pytest.mark.parametrize(
    "content",
    [
        '  Original error text\n"quoted"',
        [
            {"type": "text", "text": "failure\n"},
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": "YQ==",
                },
            },
        ],
    ],
)
def test_portable_error_tool_cycle_preserves_original_content_and_status(
    error, content
):
    import json

    from self_context.protocols.portable import TOOL_RESULT_MARKER

    wire = request("anthropic")
    original = wire["messages"][2]["content"][0]
    original.update(is_error=error, content=deepcopy(content))
    anth, oai = codec_for("anthropic"), codec_for("openai")
    portable = oai.encode_request(anth.decode_request(wire))
    tool = next(m for m in portable["messages"] if m["role"] == "tool")
    envelope = json.loads(tool["content"])
    assert envelope == {
        "$self_context": TOOL_RESULT_MARKER,
        "is_error": error,
        "content": content,
    }
    assert tool["tool_call_id"] == original["tool_use_id"]
    restored = anth.encode_request(oai.decode_request(portable))
    assert restored["messages"][2]["content"][0] == original
    # Editing a decoded OpenAI envelope must not lose its error status.
    canonical = oai.decode_request(portable)
    canonical.max_tokens += 1
    assert (
        oai.encode_request(canonical)["messages"][3]["content"]
        == tool["content"]
    )


@pytest.mark.parametrize(
    "content",
    [
        "",
        "  unchanged\r\n",
        '{ "is_error": true, "content": "ordinary" }',
        '{"$self_context":"different-marker","is_error":true,"content":"ordinary"}',
    ],
)
def test_original_openai_tool_strings_remain_byte_exact_after_canonical_edit(
    content,
):
    wire = request("openai")
    wire["messages"][3]["content"] = content
    codec = codec_for("openai")
    canonical = codec.decode_request(wire)
    assert canonical.messages[3].content[0].is_error is None
    canonical.max_tokens = (
        222  # Exercise reconstruction, not just the raw snapshot.
    )
    assert (
        codec.encode_request(canonical)["messages"][3]["content"].encode()
        == content.encode()
    )


@pytest.mark.parametrize("read,write", [(0, 0), (8, 0), (0, 3), (8, 3)])
def test_portable_cache_counts_roundtrip_without_double_counting_and_sdk_parse(
    read, write
):
    from openai.types.chat import ChatCompletion

    wire = response("anthropic")
    wire["usage"].update(
        input_tokens=12,
        cache_read_input_tokens=read,
        cache_creation_input_tokens=write,
    )
    anth, oai = codec_for("anthropic"), codec_for("openai")
    portable = oai.encode_response(anth.decode_response(wire))
    usage = portable["usage"]
    assert usage["prompt_tokens"] == 12 + read + write
    assert usage["total_tokens"] == 19 + read + write
    assert usage["prompt_tokens_details"] == {
        "cached_tokens": read,
        "cache_creation_tokens": write,
    }
    parsed = ChatCompletion.model_validate(portable)
    assert (
        parsed.usage.prompt_tokens_details.model_extra["cache_creation_tokens"]
        == write
    )
    canonical = oai.decode_response(parsed.model_dump(exclude_unset=True))
    # SDK serialization has optional choice fields; the codec accepts the standard envelope.
    assert canonical.usage.input_tokens == 12 + read + write
    restored = anth.encode_response(canonical)
    assert restored["usage"] == wire["usage"]


def test_sdk_parses_stop_extension_and_restores_anthropic_metadata():
    from openai.types.chat import ChatCompletion

    wire = response("anthropic")
    wire.update(stop_reason="stop_sequence", stop_sequence="</answer>")
    portable = codec_for("openai").encode_response(
        codec_for("anthropic").decode_response(wire)
    )
    parsed = ChatCompletion.model_validate(portable)
    assert (
        parsed.model_extra["self_context_stop"]["stop_sequence"] == "</answer>"
    )
    canonical = codec_for("openai").decode_response(
        parsed.model_dump(exclude_unset=True)
    )
    assert (
        codec_for("anthropic").encode_response(canonical)["stop_sequence"]
        == "</answer>"
    )


def test_anthropic_native_active_reconstruction_preserves_signed_blocks_and_cache_configuration():
    wire = request("anthropic")
    wire["system"] = [
        {
            "type": "text",
            "text": "Follow repository instructions.",
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }
    ]
    signed = {
        "type": "thinking",
        "thinking": "Inspect the files.",
        "signature": "opaque-signed-value",
    }
    redacted = {"type": "redacted_thinking", "data": "opaque-redacted-value"}
    wire["messages"][1]["content"][0:0] = [signed, redacted]
    wire["messages"][2]["content"][0]["is_error"] = True
    wire["thinking"] = {"type": "enabled", "budget_tokens": 64}
    codec = codec_for("anthropic")
    canonical = codec.decode_request(wire)
    canonical.max_tokens += (
        100  # Active orchestration edits force reconstruction.
    )
    reconstructed = codec.encode_request(canonical)
    assert reconstructed["messages"] == wire["messages"]
    assert reconstructed["system"] == wire["system"]
    assert reconstructed["thinking"] == wire["thinking"]
    assert reconstructed["messages"][1]["content"][:2] == [signed, redacted]


def test_realistic_cache_config_is_rejected_before_cross_provider_call():
    wire = request("anthropic")
    wire.update(model="claude-test", max_tokens=1024)
    wire["system"] = [
        {
            "type": "text",
            "text": "Repository instruction prefix.",
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }
    ]
    canonical = codec_for("anthropic").decode_request(wire)
    assert codec_for("anthropic").encode_request(canonical) == wire
    with pytest.raises(ProtocolError, match="cache control"):
        codec_for("openai").encode_request(canonical)


def test_portable_error_envelope_does_not_hide_nonportable_cache_hints_or_signed_blocks():
    wire = request("anthropic")
    result = wire["messages"][2]["content"][0]
    result["is_error"] = True
    for block in [
        {
            "type": "text",
            "text": "Output",
            "cache_control": {"type": "ephemeral"},
        },
        {"type": "thinking", "thinking": "Opaque", "signature": "signature"},
    ]:
        result["content"] = [block]
        canonical = codec_for("anthropic").decode_request(wire)
        with pytest.raises(ProtocolError):
            codec_for("openai").encode_request(canonical)


def test_cache_extension_counts_are_validated_before_conversion():
    wire = response("openai")
    wire["usage"]["prompt_tokens_details"]["cache_creation_tokens"] = 15
    with pytest.raises(ProtocolError, match="exceeds input"):
        codec_for("openai").decode_response(wire)


def test_reserved_error_envelope_invalid_schema_is_not_silently_treated_as_plain_text():
    import json

    from self_context.protocols.portable import TOOL_RESULT_MARKER

    wire = request("openai")
    wire["messages"][3]["content"] = json.dumps(
        {
            "$self_context": TOOL_RESULT_MARKER,
            "is_error": "yes",
            "content": "Output",
        }
    )
    with pytest.raises(ProtocolError):
        codec_for("openai").decode_request(wire)


@pytest.mark.parametrize("reason", ["pause_turn", "refusal"])
def test_other_normal_anthropic_stop_reasons_use_portable_metadata(reason):
    wire = response("anthropic", "end_turn")
    wire.update(stop_reason=reason, stop_sequence=None)
    wire["content"] = [{"type": "text", "text": "The response text."}]
    anth, oai = codec_for("anthropic"), codec_for("openai")
    portable = oai.encode_response(anth.decode_response(wire))
    assert portable["choices"][0]["finish_reason"] == "stop"
    assert portable["self_context_stop"]["stop_reason"] == reason
    assert (
        anth.encode_response(oai.decode_response(portable))["stop_reason"]
        == reason
    )


@pytest.fixture
def sglang_completion():
    """Authorized self-authored 'OK' response from the real Qwen3.8 smoke, no secrets."""
    import json
    from pathlib import Path

    return json.loads(
        (
            Path(__file__).parent
            / "fixtures/protocols/sglang_chat_completion.json"
        ).read_text()
    )


def test_real_sglang_fixture_converts_to_official_anthropic_sdk_message(
    sglang_completion,
):
    from anthropic.types import Message as SDKMessage

    oai, anth = codec_for("openai"), codec_for("anthropic")
    canonical = oai.decode_response(sglang_completion)
    assert canonical.usage.input_tokens == 17
    assert canonical.usage.output_tokens == 2
    assert canonical.usage.reasoning_tokens == 0
    assert canonical.usage.cache_read_input_tokens == 0
    assert (
        canonical.stop_sequence is None
    )  # matched_stop is a token ID, not a stop string.
    converted = anth.encode_response(canonical)
    parsed = SDKMessage.model_validate(converted)
    assert parsed.content[0].text == "OK"
    assert parsed.usage.input_tokens == 17
    assert parsed.usage.output_tokens == 2
    metadata = parsed.model_extra["self_context_response_metadata"][
        "providers"
    ]["openai"]
    assert metadata["choice"]["matched_stop"] == 248046
    assert type(metadata["choice"]["matched_stop"]) is int
    assert metadata["choice"]["logprobs"] is None
    assert metadata["message"]["reasoning_content"] is None
    assert metadata["usage"]["reasoning_tokens"] == 0
    assert metadata["envelope"]["metadata"] == sglang_completion["metadata"]
    restored = anth.decode_response(parsed.model_dump())
    assert restored.usage.reasoning_tokens == 0
    assert (
        oai.decode_response(oai.encode_response(restored)).usage.input_tokens
        == 17
    )


def test_real_sglang_same_wire_is_exact_even_after_cross_encoding(
    sglang_completion,
):
    import json

    codec = codec_for("openai")
    canonical = codec.decode_response(sglang_completion)
    assert codec.encode_response(canonical) == sglang_completion
    assert json.dumps(codec.encode_response(canonical)) == json.dumps(
        sglang_completion
    )
    codec_for("anthropic").encode_response(canonical)
    assert codec.encode_response(canonical) == sglang_completion
    canonical.model = (
        "edited-model"  # Force reconstruction; still keep source diagnostics.
    )
    rebuilt = codec.encode_response(canonical)
    assert rebuilt["choices"][0]["matched_stop"] == 248046
    assert rebuilt["choices"][0]["logprobs"] is None
    assert rebuilt["usage"]["reasoning_tokens"] == 0
    assert rebuilt["metadata"] == sglang_completion["metadata"]


@pytest.mark.parametrize(
    "placement", ["reasoning_tokens", "completion_tokens_details"]
)
@pytest.mark.parametrize("count", [0, 1, 2])
def test_sglang_and_standard_reasoning_counts_survive_response_sidecar(
    sglang_completion, placement, count
):
    from anthropic.types import Message as SDKMessage

    wire = deepcopy(sglang_completion)
    wire["usage"].pop("reasoning_tokens")
    wire["usage"][placement] = (
        count
        if placement == "reasoning_tokens"
        else {"reasoning_tokens": count, "accepted_prediction_tokens": 0}
    )
    oai, anth = codec_for("openai"), codec_for("anthropic")
    canonical = oai.decode_response(wire)
    assert canonical.usage.reasoning_tokens == count
    converted = anth.encode_response(canonical)
    sdk = SDKMessage.model_validate(converted)
    assert sdk.usage.input_tokens == 17
    assert (
        sdk.usage.output_tokens == 2
    )  # Reasoning tokens are a subset, not an addition.
    assert (
        converted["self_context_response_metadata"]["providers"]["openai"][
            "usage"
        ][placement]
        == wire["usage"][placement]
    )
    restored = anth.decode_response(sdk.model_dump())
    assert restored.usage.reasoning_tokens == count
    assert (
        oai.decode_response(
            oai.encode_response(restored)
        ).usage.reasoning_tokens
        == count
    )
    assert oai.encode_response(canonical) == wire


def test_logprobs_and_backend_diagnostics_remain_typed_response_metadata(
    sglang_completion,
):
    from anthropic.types import Message as SDKMessage

    wire = deepcopy(sglang_completion)
    logprobs = {
        "content": [
            {
                "token": "OK",
                "bytes": [79, 75],
                "logprob": -0.05,
                "top_logprobs": [
                    {"token": "OK", "bytes": [79, 75], "logprob": -0.05}
                ],
            }
        ]
    }
    wire["choices"][0]["logprobs"] = logprobs
    wire["choices"][0]["backend_diagnostics"] = {
        "decode_batch": 3,
        "score": 0.25,
    }
    wire["choices"][0]["message"][
        "reasoning_content"
    ] = "Self-authored diagnostic thought."
    canonical = codec_for("openai").decode_response(wire)
    converted = codec_for("anthropic").encode_response(canonical)
    parsed = SDKMessage.model_validate(converted)
    metadata = parsed.model_extra["self_context_response_metadata"][
        "providers"
    ]["openai"]
    assert metadata["choice"]["logprobs"] == logprobs
    assert metadata["choice"]["backend_diagnostics"] == {
        "decode_batch": 3,
        "score": 0.25,
    }
    assert (
        metadata["message"]["reasoning_content"]
        == "Self-authored diagnostic thought."
    )
    assert converted["content"] == [{"type": "text", "text": "OK"}]
    assert codec_for("openai").encode_response(canonical) == wire


@pytest.mark.parametrize(
    "details",
    [
        None,
        {"cached_tokens": None, "cache_creation_tokens": None},
        {"cached_tokens": 5, "cache_creation_tokens": 3},
    ],
)
def test_nullable_usage_details_and_cached_counts_are_not_double_counted(
    sglang_completion, details
):
    wire = deepcopy(sglang_completion)
    wire["usage"]["prompt_tokens_details"] = details
    canonical = codec_for("openai").decode_response(wire)
    converted = codec_for("anthropic").encode_response(canonical)
    cached = details is not None and details.get("cached_tokens") == 5
    assert converted["usage"]["input_tokens"] == (9 if cached else 17)
    assert converted["usage"]["cache_read_input_tokens"] == (5 if cached else 0)
    assert converted["usage"]["cache_creation_input_tokens"] == (
        3 if cached else 0
    )
    restored = codec_for("anthropic").decode_response(converted)
    assert restored.usage.input_tokens == 17
    assert (
        codec_for("openai").encode_response(restored)["usage"]["prompt_tokens"]
        == 17
    )
    assert codec_for("openai").encode_response(canonical) == wire


def test_response_metadata_is_not_an_upstream_request_option(sglang_completion):
    converted = codec_for("anthropic").encode_response(
        codec_for("openai").decode_response(sglang_completion)
    )
    canonical_response = codec_for("anthropic").decode_response(converted)
    next_request = CanonicalRequest(
        model="model", max_tokens=8, messages=[canonical_response.message]
    )
    encoded = codec_for("openai").encode_request(next_request)
    assert "self_context_response_metadata" not in encoded
    assert "matched_stop" not in str(encoded)
    # Generation-specific unknown request parameters still fail before transport.
    original_request = request("openai")
    original_request["sglang_only_generation_option"] = 3
    with pytest.raises(ProtocolError):
        codec_for("anthropic").encode_request(
            codec_for("openai").decode_request(original_request)
        )


def test_sdk_default_null_message_fields_can_be_used_in_cross_protocol_request(
    sglang_completion,
):
    from anthropic.types import Message as SDKMessage
    from openai.types.chat import ChatCompletion

    oai, anth = codec_for("openai"), codec_for("anthropic")
    sdk_reply = ChatCompletion.model_validate(sglang_completion).model_dump()
    canonical = oai.decode_response(sdk_reply)
    followup = CanonicalRequest(
        model="test", max_tokens=16, messages=[canonical.message]
    )
    converted = anth.encode_request(followup)
    assert converted["messages"] == [{"role": "assistant", "content": "OK"}]
    converted_reply = SDKMessage.model_validate(
        anth.encode_response(canonical)
    ).model_dump()
    assistant = anth.decode_response(converted_reply).message
    followup.messages = [assistant]
    assert oai.encode_request(followup)["messages"][0]["content"] == [
        {"type": "text", "text": "OK"}
    ]


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_transport_error_payloads_never_leak_auth_material(protocol):
    wire = {
        "error": {
            "type": "authentication_error",
            "message": "SECRET-TOKEN",
            "status": 401,
        }
    }
    with pytest.raises(ProtocolError) as exc:
        codec_for(protocol).decode_response(wire)
    assert "SECRET-TOKEN" not in str(exc.value)
    assert "authentication_error" not in str(exc.value)


@pytest.mark.parametrize("include_usage", [False, True])
def test_stream_usage_preference_is_transport_metadata_not_anthropic_generation(
    include_usage,
):
    wire = request("openai")
    wire.update(stream=True, stream_options={"include_usage": include_usage})
    oai, anth = codec_for("openai"), codec_for("anthropic")
    canonical = oai.decode_request(wire)
    assert "stream_options" not in canonical.extras
    assert canonical.stream_options.include_usage is include_usage
    assert oai.encode_request(canonical) == wire
    canonical.stream = (
        False  # Same change made by the buffered provider adapter.
    )
    native = anth.encode_request(canonical)
    assert not native.get("stream", False)
    assert "stream_options" not in native
    assert canonical.stream_options.include_usage is include_usage
    rebuilt = oai.encode_request(canonical)
    assert rebuilt["stream_options"] == {"include_usage": include_usage}
    assert not rebuilt.get("stream", False)


@pytest.mark.parametrize("options", [None, {}])
def test_nullable_and_empty_stream_options_preserve_native_openai_replay(
    options,
):
    wire = request("openai")
    wire.update(stream=True, stream_options=options)
    canonical = codec_for("openai").decode_request(wire)
    assert codec_for("openai").encode_request(canonical) == wire
    assert "stream_options" not in codec_for("anthropic").encode_request(
        canonical
    )
    assert (
        codec_for("anthropic")
        .decode_request(request("anthropic"))
        .stream_options
        is None
    )


@pytest.mark.parametrize("value", [None, 0, 1, "true", [], {}])
def test_stream_include_usage_requires_an_actual_boolean(value):
    wire = request("openai")
    wire.update(stream=True, stream_options={"include_usage": value})
    with pytest.raises(ProtocolError):
        codec_for("openai").decode_request(wire)


def test_unknown_stream_options_are_preserved_natively_but_not_silently_ignored():
    wire = request("openai")
    wire.update(
        stream=True,
        stream_options={"include_usage": True, "future_option": "value"},
    )
    canonical = codec_for("openai").decode_request(wire)
    assert codec_for("openai").encode_request(canonical) == wire
    with pytest.raises(ProtocolError, match="stream transport"):
        codec_for("anthropic").encode_request(canonical)
    # Real generation options are still rejected even when include_usage is portable.
    del wire["stream_options"]["future_option"]
    wire["seed"] = 7
    with pytest.raises(ProtocolError, match="Provider-specific"):
        codec_for("anthropic").encode_request(
            codec_for("openai").decode_request(wire)
        )


@pytest.mark.parametrize("include_usage", [False, True])
def test_anthropic_backend_raw_accepts_buffered_openai_stream_transport_options(
    include_usage,
):
    import asyncio
    import json

    import httpx

    from self_context.providers import AnthropicBackend
    from self_context.providers.transport import HTTPTransport

    sent = []

    def serve(incoming):
        sent.append(json.loads(incoming.content))
        return httpx.Response(200, json=response("anthropic", "end_turn"))

    async def scenario():
        transport = HTTPTransport(
            base_url="http://codec-test/v1",
            api_key="test",
            transport=httpx.MockTransport(serve),
        )
        backend = AnthropicBackend(
            model="test", max_tokens=32, transport=transport
        )
        try:
            wire = request("openai")
            wire.update(
                stream=True, stream_options={"include_usage": include_usage}
            )
            status, payload = await backend.raw(wire)
            assert status == 200
            assert payload["choices"][0]["message"]["content"] == "Reading"
            assert len(sent) == 1
            assert sent[0]["stream"] is False
            assert "stream_options" not in sent[0]
            assert "include_usage" not in sent[0]
        finally:
            await backend.aclose()

    asyncio.run(scenario())


def test_gateway_buffered_passthrough_accepts_include_usage_request(tmp_path):
    import asyncio
    import json

    import httpx

    from self_context.gateway import GatewayConfig, create_app

    sent = []

    def serve(incoming):
        sent.append(json.loads(incoming.content))
        return httpx.Response(200, json=response("anthropic", "end_turn"))

    app = create_app(
        GatewayConfig(
            provider="anthropic",
            base_url="http://codec-test/v1",
            model="test",
            max_tokens=32,
            default_mode="passthrough",
            trace_path=str(tmp_path / "trace"),
        ),
        transport=httpx.MockTransport(serve),
    )

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway-test",
        ) as client:
            wire = request("openai")
            wire.update(stream=True, stream_options={"include_usage": True})
            result = await client.post("/v1/chat/completions", json=wire)
            assert result.status_code == 200
            assert result.headers["content-type"].startswith(
                "text/event-stream"
            )
            chunks = [
                json.loads(line[6:])
                for line in result.text.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            assert any(
                chunk.get("usage", {}).get("prompt_tokens") == 20
                for chunk in chunks
            )
            assert "[DONE]" in result.text
            assert len(sent) == 1 and "stream_options" not in sent[0]

    asyncio.run(scenario())
