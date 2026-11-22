"""OpenAI Chat Completions request and response conversion."""

from __future__ import annotations

from copy import deepcopy
from time import time
from typing import Any

from .base import (
    CanonicalRequest,
    CanonicalResponse,
    MessageCodec,
    ProtocolError,
    extras_for,
    remember,
    replay,
)
from .openai_content import decode_message, encode_message, expand_messages
from .portable import STOP_METADATA_FIELD, decode_stop_metadata
from .response_metadata import (
    RESPONSE_METADATA_FIELD,
    add_response_metadata,
    prepare_response,
    read_response_metadata,
)
from .stream_options import decode_stream_options, encode_stream_options
from .tools import decode_choice, decode_tools, encode_choice, encode_tools
from .usage import decode_usage, encode_usage
from .validation import (
    array,
    check_generation,
    nonempty_response,
    obj,
    optional_fields,
    string,
    unknown,
)


class OpenAICodec(MessageCodec):
    """Validate and translate the OpenAI messages protocol."""

    protocol = "openai"

    def decode_request(self, payload: dict[str, Any]) -> CanonicalRequest:
        """Decode a OpenAI request while retaining native wire metadata."""
        payload = obj(payload)
        if "max_tokens" in payload and "max_completion_tokens" in payload:
            raise ProtocolError("Ambiguous OpenAI token limit fields")
        limit_field = (
            "max_completion_tokens"
            if "max_completion_tokens" in payload
            else "max_tokens"
        )
        choice, _ = decode_choice(payload.get("tool_choice"), self.protocol)
        request = CanonicalRequest(
            source=self.protocol,
            model=string(payload.get("model"), nonempty=True),
            messages=[
                decode_message(m)
                for m in array(payload.get("messages"), nonempty=True)
            ],
            tools=decode_tools(payload.get("tools"), self.protocol),
            max_tokens=payload.get(limit_field),
            token_limit_field=limit_field if limit_field in payload else None,
            temperature=payload.get("temperature"),
            top_p=payload.get("top_p"),
            stop=deepcopy(payload.get("stop")),
            tool_choice=choice,
            parallel_tool_calls=payload.get("parallel_tool_calls"),
            stream=payload.get("stream", False),
            stream_options=decode_stream_options(payload.get("stream_options")),
            extras=unknown(
                payload,
                {
                    "model",
                    "messages",
                    "tools",
                    "max_tokens",
                    "max_completion_tokens",
                    "temperature",
                    "top_p",
                    "stop",
                    "tool_choice",
                    "parallel_tool_calls",
                    "stream",
                    "stream_options",
                },
            ),
        )
        check_generation(request)
        return remember(request, payload)

    def encode_request(self, request: CanonicalRequest) -> dict[str, Any]:
        """Encode a portable request as a OpenAI request."""
        check_generation(request)
        raw = replay(request, self.protocol)
        if raw is not None:
            return raw
        result = extras_for(request, self.protocol)
        result.update(
            model=request.model, messages=expand_messages(request.messages)
        )
        optional_fields(
            result,
            tools=encode_tools(request.tools, self.protocol),
            temperature=request.temperature,
            top_p=request.top_p,
            stop=request.stop,
            stream_options=encode_stream_options(request.stream_options),
            tool_choice=encode_choice(
                request.tool_choice, request.parallel_tool_calls, self.protocol
            ),
            parallel_tool_calls=request.parallel_tool_calls,
        )
        if request.max_tokens is not None:
            field = (
                request.token_limit_field
                if request.source == self.protocol
                else "max_tokens"
            )
            if field not in {None, "max_tokens", "max_completion_tokens"}:
                raise ProtocolError("Unsupported token limit field")
            result[field or "max_tokens"] = request.max_tokens
        if request.stream:
            result["stream"] = True
        return result

    def decode_response(self, payload: dict[str, Any]) -> CanonicalResponse:
        """Decode a OpenAI reply without changing its recorded usage."""
        payload = obj(payload)
        choices = array(payload.get("choices"), nonempty=True)
        # One conversation state cannot represent n-way choices without
        # selection policy.
        if len(choices) != 1:
            raise ProtocolError(
                "Multiple response choices require an explicit selection policy"
            )
        choice = obj(choices[0])
        if choice.get("index", 0) != 0:
            raise ProtocolError("Unsupported response choice index")
        message = decode_message(choice.get("message"))
        if message.role != "assistant" or not message.content:
            raise ProtocolError("Expected a nonempty assistant response")
        nonempty_response(message.content)
        reason = choice.get("finish_reason")
        if reason is not None:
            string(reason)
        mapping = {
            "stop": "end_turn",
            "length": "max_tokens",
            "tool_calls": "tool_use",
            "content_filter": "content_filter",
            None: None,
        }
        if reason not in mapping:
            raise ProtocolError("Unsupported OpenAI finish reason")
        stop_reason, stop_sequence = mapping[reason], None
        if STOP_METADATA_FIELD in payload:
            if reason != "stop":
                raise ProtocolError(
                    "Portable stop metadata conflicts with finish reason"
                )
            stop_reason, stop_sequence = decode_stop_metadata(
                payload[STOP_METADATA_FIELD]
            )
        response = CanonicalResponse(
            source=self.protocol,
            id=payload.get("id"),
            model=payload.get("model"),
            messages=[message],
            usage=decode_usage(payload.get("usage"), self.protocol),
            stop_reason=stop_reason,
            stop_sequence=stop_sequence,
            extras=unknown(
                payload,
                {
                    "id",
                    "model",
                    "choices",
                    "usage",
                    STOP_METADATA_FIELD,
                    RESPONSE_METADATA_FIELD,
                },
            ),
            choice_extras=unknown(
                choice, {"index", "message", "finish_reason"}
            ),
        )
        read_response_metadata(response, payload)
        for value in (response.id, response.model):
            if value is not None:
                string(value)
        return remember(response, payload)

    def encode_response(self, response: CanonicalResponse) -> dict[str, Any]:
        """Encode a portable reply as a OpenAI response."""
        if (
            len(response.messages) != 1
            or response.message.role != "assistant"
            or not response.message.content
        ):
            raise ProtocolError("Expected one nonempty assistant response")
        nonempty_response(response.message.content)
        raw = replay(response, self.protocol)
        if raw is not None:
            return raw
        response = prepare_response(response, self.protocol)
        extra = deepcopy(response.extras)
        mapping = {
            "end_turn": "stop",
            "max_tokens": "length",
            "tool_use": "tool_calls",
            "content_filter": "content_filter",
            None: None,
        }
        if (
            response.stop_sequence is not None
            and response.stop_reason != "stop_sequence"
        ):
            raise ProtocolError(
                "Stop sequence requires the stop_sequence reason"
            )
        if response.stop_reason in {"stop_sequence", "pause_turn", "refusal"}:
            reason = "stop"
            extra[STOP_METADATA_FIELD] = {
                "version": 1,
                "stop_reason": response.stop_reason,
                "stop_sequence": response.stop_sequence,
            }
        elif response.stop_reason in mapping:
            reason = mapping[response.stop_reason]
        else:
            raise ProtocolError("Stop reason cannot be represented by OpenAI")
        message = encode_message(response.message)
        if isinstance(message.get("content"), list):
            blocks = message["content"]
            if any(
                set(block) != {"type", "text"} or block["type"] != "text"
                for block in blocks
            ):
                raise ProtocolError(
                    "OpenAI response content requires text blocks"
                )
            message["content"] = "".join(block["text"] for block in blocks)
        result = {
            **extra,
            "object": "chat.completion",
            "choices": [
                {
                    **response.choice_extras,
                    "index": 0,
                    "message": message,
                    "finish_reason": reason,
                }
            ],
        }
        result.setdefault("created", int(time()))
        return add_response_metadata(
            optional_fields(
                result,
                id=response.id,
                model=response.model,
                usage=encode_usage(response.usage, self.protocol)
                if response.usage
                else None,
            ),
            response,
        )
