"""Provider-independent message types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal

Protocol = Literal["openai", "anthropic"]


class ProtocolError(ValueError):
    """Invalid wire data, described without payload values."""


@dataclass(kw_only=True)
class WireData:
    """Wire provenance and unmodified provider-specific fields."""

    source: Protocol | None = None
    extras: dict[str, Any] = field(default_factory=dict)
    _raw: dict[str, Any] | None = field(default=None, repr=False, compare=False)
    _snapshot: Any = field(default=None, repr=False, compare=False)


@dataclass
class Content(WireData):
    """A portable text, image, reasoning, or tool interaction block."""

    kind: str = "text"
    text: str | None = None
    id: str | None = None
    name: str | None = None
    arguments: dict[str, Any] | None = None
    arguments_json: str | None = None
    tool_use_id: str | None = None
    content: str | list[Content] | None = None
    is_error: bool | None = None
    image: dict[str, Any] | None = None
    signature: str | None = None
    data: str | None = None
    cache_control: dict[str, Any] | None = None


@dataclass
class Message(WireData):
    """A conversation role and its ordered content blocks."""

    role: str = "user"
    content: list[Content] = field(default_factory=list)
    name: str | None = None
    # Retains OAI null/string/list representation without changing semantic
    # content.
    content_format: str | None = None


@dataclass
class Tool(WireData):
    """A tool's name, schema, and provider-specific cache metadata."""

    name: str = ""
    description: str | None = None
    input_schema: dict[str, Any] = field(default_factory=dict)
    cache_control: dict[str, Any] | None = None


@dataclass
class Usage(WireData):
    """Recorded provider token counts, including cache and reasoning subsets."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    total_tokens: int | None = None
    # A subset of output_tokens, never an additional completion-token charge.
    reasoning_tokens: int | None = None


@dataclass
class StreamOptions(WireData):
    """Harness transport preferences, not model-generation policy."""

    include_usage: bool | None = None


@dataclass
class CanonicalRequest(WireData):
    """Protocol-independent conversation and generation settings."""

    model: str = ""
    messages: list[Message] = field(default_factory=list)
    tools: list[Tool] | None = None
    max_tokens: int | None = None
    # OAI supports two distinct limit fields. Do not combine them silently.
    token_limit_field: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    stop: list[str] | str | None = None
    tool_choice: dict[str, str] | None = None
    parallel_tool_calls: bool | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None


@dataclass
class CanonicalResponse(WireData):
    """Protocol-independent reply, usage, and stopping metadata."""

    id: str | None = None
    model: str | None = None
    messages: list[Message] = field(default_factory=list)
    usage: Usage | None = None
    stop_reason: str | None = None
    stop_sequence: str | None = None
    choice_extras: dict[str, Any] = field(default_factory=dict)
    provider_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def message(self) -> Message:
        """Return the first response message or reject an empty response."""
        if not self.messages:
            raise ProtocolError("Response has no messages")
        return self.messages[0]


class MessageCodec(ABC):
    """Bidirectional conversion between one provider wire and portable data."""

    protocol: Protocol

    @abstractmethod
    def decode_request(self, payload: dict[str, Any]) -> CanonicalRequest:
        """Validate a wire request and convert it to portable data."""

    @abstractmethod
    def encode_request(self, request: CanonicalRequest) -> dict[str, Any]:
        """Encode a portable request in the target provider's protocol."""

    @abstractmethod
    def decode_response(self, payload: dict[str, Any]) -> CanonicalResponse:
        """Validate a wire response and convert it to portable data."""

    @abstractmethod
    def encode_response(self, response: CanonicalResponse) -> dict[str, Any]:
        """Encode a portable response in the target provider's protocol."""


def remember(value: WireData, payload: dict[str, Any]) -> Any:
    """Save a deep wire snapshot for exact same-protocol round trips."""
    # These helpers own WireData's raw/snapshot representation.
    # pylint: disable=protected-access
    value._raw = deepcopy(payload)
    value._snapshot = deepcopy(value)
    value._snapshot._raw = None
    value._snapshot._snapshot = None
    return value


def replay(value: WireData, protocol: Protocol) -> dict[str, Any] | None:
    """Return the original payload only when its portable value is unchanged."""
    # These helpers own WireData's raw/snapshot representation.
    # pylint: disable=protected-access
    if (
        value.source == protocol
        and value._raw is not None
        and value == value._snapshot
    ):
        return deepcopy(value._raw)
    return None


def extras_for(value: WireData, protocol: Protocol) -> dict[str, Any]:
    """Copy extra fields only when the target protocol can represent them."""
    if value.extras and value.source != protocol:
        raise ProtocolError(
            "Provider-specific fields cannot be represented by target protocol"
        )
    return deepcopy(value.extras)
