"""Response-only diagnostic sidecars; never upstream request parameters.

A target response can lack fields such as OpenAI log probabilities, backend stop
IDs, model weight metadata, or reasoning-token diagnostics. Preserve those typed
values in a versioned response extension rather than rejecting a valid
completion.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .base import CanonicalResponse, Content, ProtocolError
from .validation import integer, obj

RESPONSE_METADATA_FIELD = "self_context_response_metadata"
_SCOPES = {"envelope", "choice", "message", "usage", "content"}


def read_response_metadata(
    response: CanonicalResponse, payload: dict[str, Any]
) -> None:
    """Retain provider response metadata outside portable reply content."""
    if RESPONSE_METADATA_FIELD not in payload:
        return
    extension = obj(payload[RESPONSE_METADATA_FIELD])
    if (
        set(extension) != {"version", "providers"}
        # Wire integer fields reject bool and numeric subclasses.
        # pylint: disable-next=unidiomatic-typecheck
        or type(extension["version"]) is not int
        or extension["version"] != 1
    ):
        raise ProtocolError("Invalid response metadata extension")
    providers = obj(extension["providers"])
    for provider, scopes in providers.items():
        if provider not in {"openai", "anthropic"}:
            raise ProtocolError("Unsupported response metadata provider")
        scopes = obj(scopes)
        if set(scopes) - _SCOPES:
            raise ProtocolError("Unsupported response metadata scope")
        for fields in scopes.values():
            obj(fields)
    response.provider_metadata = deepcopy(providers)
    if response.usage is not None and response.usage.reasoning_tokens is None:
        fields = providers.get("openai", {}).get("usage", {})
        response.usage.reasoning_tokens = reasoning_count(fields)


def reasoning_count(fields: dict[str, Any]) -> int | None:
    """Read the reasoning-token subset without adding a second charge."""
    details = fields.get("completion_tokens_details")
    detailed = (
        obj(details).get("reasoning_tokens") if details is not None else None
    )
    top_level = fields.get("reasoning_tokens")
    # Official completion-token detail count takes precedence; both original
    # values remain in the sidecar if a backend reports conflicting diagnostics.
    if top_level is not None:
        integer(top_level)
    return (
        integer(detailed)
        if detailed is not None
        else integer(top_level)
        if top_level is not None
        else None
    )


def prepare_response(
    response: CanonicalResponse, target: str
) -> CanonicalResponse:
    """Retain source metadata outside the target API structure."""
    clean = deepcopy(response)
    if response.source is None or response.source == target:
        return clean
    source = response.source
    scopes = clean.provider_metadata.setdefault(source, {})
    usage_fields = deepcopy(response.usage.extras) if response.usage else {}
    if (
        response.usage
        and response.usage.reasoning_tokens is not None
        and source == "openai"
    ):
        details = usage_fields.get("completion_tokens_details")
        if isinstance(details, dict) and "reasoning_tokens" in details:
            details["reasoning_tokens"] = response.usage.reasoning_tokens
        elif "reasoning_tokens" not in usage_fields:
            usage_fields["reasoning_tokens"] = response.usage.reasoning_tokens
    fields_by_scope = {
        "envelope": response.extras,
        "choice": response.choice_extras,
        "message": response.message.extras,
        "usage": usage_fields,
    }
    if response.message.name is not None:
        fields_by_scope["message"] = {
            **response.message.extras,
            "name": response.message.name,
        }
    for scope, fields in fields_by_scope.items():
        if fields:
            scopes.setdefault(scope, {}).update(deepcopy(fields))
    clean.extras = {}
    clean.choice_extras = {}
    clean.message.extras = {}
    clean.message.name = None
    _retain_content_metadata(clean.message.content, scopes, target)
    if clean.usage:
        clean.usage.extras = {}
        # The target standard usage object has no reasoning-count equivalent.
        # The canonical original and the response sidecar retain it separately.
        clean.usage.reasoning_tokens = None
    return clean


def add_response_metadata(
    payload: dict[str, Any], response: CanonicalResponse
) -> dict[str, Any]:
    """Restore metadata supported by the response's target protocol."""
    if response.provider_metadata:
        payload[RESPONSE_METADATA_FIELD] = {
            "version": 1,
            "providers": deepcopy(response.provider_metadata),
        }
    return payload


def _retain_content_metadata(
    blocks: list[Content], scopes: dict[str, Any], target: str, prefix: str = ""
) -> None:
    """Preserve native content metadata during response translation."""
    for index, block in enumerate(blocks):
        path = f"{prefix}{index}"
        # Opaque blocks are content, not diagnostics. Do not pretend unknown
        # content types (or signed thinking) have a foreign standard equivalent.
        if block.kind != "opaque" and block.source != target and block.extras:
            scopes.setdefault("content", {}).setdefault(path, {}).update(
                deepcopy(block.extras)
            )
            block.extras = {}
        if isinstance(block.content, list):
            _retain_content_metadata(
                block.content, scopes, target, path + ".content."
            )
