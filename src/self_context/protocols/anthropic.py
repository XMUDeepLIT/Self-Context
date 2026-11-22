"""Anthropic Messages codec, independent from the upstream HTTP transport."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .anthropic_content import (
    decode_blocks,
    decode_message,
    encode_block,
    encode_message,
)
from .base import (
    CanonicalRequest,
    CanonicalResponse,
    Message,
    MessageCodec,
    ProtocolError,
    extras_for,
    remember,
    replay,
)
from .response_metadata import (
    RESPONSE_METADATA_FIELD,
    add_response_metadata,
    prepare_response,
    read_response_metadata,
)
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


class AnthropicCodec(MessageCodec):
    """Validate and translate the Anthropic messages protocol."""

    protocol = "anthropic"

    def decode_request(self, payload: dict[str, Any]) -> CanonicalRequest:
        """Decode a Anthropic request while retaining native wire metadata."""
        payload = obj(payload)
        messages = []
        if "system" in payload:
            blocks, form = decode_blocks(payload["system"])
            if any(block.kind != "text" for block in blocks):
                raise ProtocolError(
                    "Anthropic system content must contain text blocks"
                )
            messages.append(
                Message(
                    role="system",
                    content=blocks,
                    source=self.protocol,
                    content_format=form,
                )
            )
        messages.extend(
            decode_message(m)
            for m in array(payload.get("messages"), nonempty=True)
        )
        choice, parallel = decode_choice(
            payload.get("tool_choice"), self.protocol
        )
        request = CanonicalRequest(
            source=self.protocol,
            model=string(payload.get("model"), nonempty=True),
            messages=messages,
            tools=decode_tools(payload.get("tools"), self.protocol),
            max_tokens=payload.get("max_tokens"),
            token_limit_field="max_tokens",
            temperature=payload.get("temperature"),
            top_p=payload.get("top_p"),
            stop=deepcopy(payload.get("stop_sequences")),
            tool_choice=choice,
            parallel_tool_calls=parallel,
            stream=payload.get("stream", False),
            extras=unknown(
                payload,
                {
                    "model",
                    "messages",
                    "system",
                    "tools",
                    "max_tokens",
                    "temperature",
                    "top_p",
                    "stop_sequences",
                    "tool_choice",
                    "stream",
                },
            ),
        )
        check_generation(request)
        if request.max_tokens is None:
            raise ProtocolError(
                "Anthropic requires a positive max_tokens limit"
            )
        return remember(request, payload)

    def encode_request(self, request: CanonicalRequest) -> dict[str, Any]:
        """Encode a portable request as a Anthropic request."""
        check_generation(request)
        if request.stream_options is not None and request.stream_options.extras:
            raise ProtocolError("Unsupported buffered stream transport option")
        if request.max_tokens is None:
            raise ProtocolError(
                "Anthropic requires a positive max_tokens limit"
            )
        raw = replay(request, self.protocol)
        if raw is not None:
            return raw
        result = extras_for(request, self.protocol)
        systems = []
        messages = []
        seen_conversation = False
        for message in request.messages:
            if message.role in {"system", "developer"}:
                if message.role == "developer":
                    raise ProtocolError(
                        "Anthropic cannot preserve the developer "
                        "instruction role"
                    )
                if seen_conversation:
                    raise ProtocolError(
                        "Anthropic cannot represent interleaved system messages"
                    )
                extras_for(message, self.protocol)
                if message.name is not None or any(
                    block.kind != "text" for block in message.content
                ):
                    raise ProtocolError(
                        "Anthropic system content must contain unnamed "
                        "text blocks"
                    )
                systems.append(message)
            else:
                seen_conversation = True
                encoded = encode_message(message)
                # Adjacent OpenAI tool results belong to one Anthropic user
                # turn.
                if (
                    message.role == "tool"
                    and messages
                    and messages[-1]["role"] == "user"
                ):
                    prior = messages[-1]["content"]
                    if isinstance(prior, list) and all(
                        b.get("type") == "tool_result" for b in prior
                    ):
                        prior.extend(encoded["content"])
                        continue
                messages.append(encoded)
        if not messages:
            raise ProtocolError("Anthropic requires conversation messages")
        result.update(
            model=request.model,
            messages=messages,
            max_tokens=request.max_tokens,
        )
        if systems:
            blocks = [
                encode_block(block)
                for message in systems
                for block in message.content
            ]
            if (
                len(systems) == 1
                and systems[0].content_format == "string"
                and len(blocks) == 1
                and set(blocks[0]) == {"type", "text"}
            ):
                result["system"] = blocks[0]["text"]
            else:
                result["system"] = blocks
        stop = [request.stop] if isinstance(request.stop, str) else request.stop
        optional_fields(
            result,
            tools=encode_tools(request.tools, self.protocol),
            temperature=request.temperature,
            top_p=request.top_p,
            stop_sequences=stop,
            tool_choice=encode_choice(
                request.tool_choice, request.parallel_tool_calls, self.protocol
            ),
        )
        if request.stream:
            result["stream"] = True
        return result

    def decode_response(self, payload: dict[str, Any]) -> CanonicalResponse:
        """Decode a Anthropic reply without changing its recorded usage."""
        payload = obj(payload)
        if payload.get("role") != "assistant":
            raise ProtocolError("Expected an assistant response")
        blocks, form = decode_blocks(payload.get("content"))
        nonempty_response(blocks)
        if any(block.kind == "tool_result" for block in blocks):
            raise ProtocolError("Tool results require a user message")
        reason = payload.get("stop_reason")
        if reason is not None:
            string(reason)
        if reason not in {
            None,
            "end_turn",
            "max_tokens",
            "stop_sequence",
            "tool_use",
            "pause_turn",
            "refusal",
        }:
            raise ProtocolError("Unsupported Anthropic stop reason")
        sequence = payload.get("stop_sequence")
        if sequence is not None:
            string(sequence)
        response = CanonicalResponse(
            source=self.protocol,
            id=payload.get("id"),
            model=payload.get("model"),
            messages=[
                Message(
                    role="assistant",
                    content=blocks,
                    source=self.protocol,
                    content_format=form,
                )
            ],
            usage=decode_usage(payload.get("usage"), self.protocol),
            stop_reason=reason,
            stop_sequence=sequence,
            extras=unknown(
                payload,
                {
                    "id",
                    "model",
                    "role",
                    "content",
                    "usage",
                    "stop_reason",
                    "stop_sequence",
                    RESPONSE_METADATA_FIELD,
                },
            ),
        )
        read_response_metadata(response, payload)
        for value in (response.id, response.model):
            if value is not None:
                string(value)
        return remember(response, payload)

    def encode_response(self, response: CanonicalResponse) -> dict[str, Any]:
        """Encode a portable reply as a Anthropic response."""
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
        result = deepcopy(response.extras)
        if response.stop_reason not in {
            None,
            "end_turn",
            "max_tokens",
            "stop_sequence",
            "tool_use",
            "pause_turn",
            "refusal",
        }:
            raise ProtocolError(
                "Stop reason cannot be represented by Anthropic"
            )
        message = encode_message(response.message)
        content = message["content"]
        # Responses use a block array even if a request message used string
        # content.
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        result.update(
            type="message",
            role="assistant",
            content=content,
            stop_reason=response.stop_reason,
            stop_sequence=response.stop_sequence,
        )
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
