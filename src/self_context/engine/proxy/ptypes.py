"""Internal request, conversation, tool, and response types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, cast

Wire = Literal["openai", "anthropic"]
# Native mode keeps harness messages; flat_xml serializes history as XML.
Mode = Literal["passthrough", "flat_xml", "self_context", "sla"]
MODES: tuple[Mode, ...] = (
    "passthrough",
    "flat_xml",
    "self_context",
    "sla",
)


def pick_mode(model: str, header: str | None, default: str) -> tuple[str, Mode]:
    """Resolve a model suffix, then header, then the configured default mode."""
    mode = default if default in MODES else "self_context"
    if header and header.strip() in MODES:
        mode = header.strip()
    if "+" in model:
        model, _, suffix = model.rpartition("+")
        if suffix == "self-context":
            suffix = "self_context"
        if suffix in MODES:
            mode = suffix
    return model, cast(Mode, mode)


@dataclass
class ToolSpec:
    """A tool as the *external* harness declared it."""

    name: str
    description: str = ""
    schema: dict = field(default_factory=dict)

    @property
    def required(self) -> list[str]:
        """Return required argument names from an incomplete tool schema."""
        req = self.schema.get("required")
        return list(req) if isinstance(req, list) else []

    @property
    def properties(self) -> dict:
        """Return tool argument schemas or an empty mapping."""
        props = self.schema.get("properties")
        return props if isinstance(props, dict) else {}


@dataclass
class Step:
    """One completed action and observation recovered from history."""

    action: str
    observation: str
    tool_name: str | None = None
    tool_args: dict | None = None
    tool_call_id: str | None = None


@dataclass
class Conversation:
    """What the proxy understood the incoming message list to mean."""

    system: str
    goal: str
    steps: list[Step] = field(default_factory=list)
    # A trailing assistant turn with no observation yet: the harness asked us to
    # continue rather than to react to a result. Rare, but it must not be
    # silently
    # folded into `steps` or the step numbering drifts from the harness's.
    dangling_action: str | None = None


@dataclass
class ProxyRequest:
    """A request normalized out of whichever wire format it arrived in."""

    wire: Wire
    model: str
    system: str
    messages: list[dict]  # verbatim, for hashing and for passthrough
    tools: list[ToolSpec]
    stream: bool
    max_tokens: int | None = None
    temperature: float | None = None
    stop: list[str] = field(default_factory=list)
    passthrough_extra: dict = field(default_factory=dict)
    # The harness's tools in OpenAI wire form (converted from Anthropic if
    # needed) and
    # its tool_choice, kept verbatim for passthrough. Context arms describe
    # tools in text instead; the baseline must see what the harness declared.
    oai_tools: list = field(default_factory=list)
    raw_body: dict | None = (
        None  # the request exactly as received (OpenAI wire)
    )
    tool_choice: object = None
    mode: Mode = "self_context"
    session_key_hint: str | None = None
    episode_key: str | None = None


@dataclass
class Commit:
    """The action(s) to hand back to the harness, after ops were stripped."""

    text: str
    tool_name: str | None = None
    tool_args: dict | None = None
    calls: list = field(default_factory=list)  # [(name, args_dict_or_raw_str)]

    @property
    def all_calls(self) -> list:
        """Return explicit calls or the legacy single-call representation."""
        if self.calls:
            return list(self.calls)
        return (
            [(self.tool_name, self.tool_args or {})] if self.tool_name else []
        )

    @property
    def is_tool_call(self) -> bool:
        """Whether this commit contains at least one tool invocation."""
        return bool(self.all_calls)


@dataclass
class UpstreamReply:
    """Provider reply with native calls, usage, and original transport data."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning: str = ""
    raw: dict | None = None
    tool_calls: list = field(default_factory=list)  # OpenAI-form, from upstream
    request_body: dict | None = None  # request body sent upstream

    @property
    def finish_reason(self) -> str:
        """Return the provider stop reason, or an empty string if absent."""
        try:
            return str(
                (self.raw or {}).get("choices", [{}])[0].get("finish_reason")
                or ""
            )
        except (AttributeError, IndexError, KeyError, TypeError):
            return ""


@dataclass
class TurnResult:
    """One completed proxy turn, ready for response and recording."""

    commit: Commit
    reply: UpstreamReply
    mode: Mode
    session_id: str
    session_match: str  # "strong" | "weak" | "cold"
    n_ops: int
    op_errors: list[str] = field(default_factory=list)
    graph_stats: dict | None = None
    n_dropped: int = 0
    n_reviewed: int = 0
    n_format_removed: int = 0
    format_removed: list = field(default_factory=list)
    fell_back: bool = False
    fallback_reason: str = ""
    # Retain the rejected upstream reply alongside the fallback response.
    discarded_reply: str = ""
    discarded_finish: str = ""
    salvaged: bool = False
    rewritten_messages: list[dict] | None = None
    upstream_bodies: list = field(default_factory=list)
    upstream_raws: list = field(default_factory=list)
    body_edits: list = field(default_factory=list)
    raw_openai: dict | None = (
        None  # self_context: upstream JSON with the graph block removed
    )
