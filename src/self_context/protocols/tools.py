"""Normalize function tools and tool-choice policies."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .base import ProtocolError, Tool, extras_for
from .validation import array, boolean, obj, optional_fields, string, unknown


def decode_tools(value: Any, protocol: str) -> list[Tool] | None:
    """Validate tool definitions and convert their input schemas."""
    if value is None:
        return None
    tools = []
    for entry in array(value):
        entry = obj(entry)
        outer = {}
        if protocol == "openai":
            if entry.get("type") != "function":
                raise ProtocolError(
                    "Only function tool definitions are supported"
                )
            outer = unknown(entry, {"type", "function"})
            entry = obj(entry.get("function"))
            schema_key = "parameters"
        else:
            schema_key = "input_schema"
        description = entry.get("description")
        if description is not None:
            string(description)
        extra = unknown(
            entry,
            {"name", "description", schema_key, "cache_control"}
            if protocol == "anthropic"
            else {"name", "description", schema_key},
        )
        if outer:
            extra["__outer__"] = outer
        tools.append(
            Tool(
                name=string(entry.get("name"), nonempty=True),
                description=description,
                input_schema=deepcopy(obj(entry.get(schema_key, {}))),
                source=protocol,
                cache_control=deepcopy(obj(entry["cache_control"]))
                if "cache_control" in entry and protocol == "anthropic"
                else None,
                extras=extra,
            )
        )
    return tools


def encode_tools(
    tools: list[Tool] | None, protocol: str
) -> list[dict[str, Any]] | None:
    """Encode portable tool definitions for the target protocol."""
    if tools is None:
        return None
    output = []
    for tool in tools:
        extra = extras_for(tool, protocol)
        outer = extra.pop("__outer__", {})
        entry = optional_fields(
            {**extra, "name": string(tool.name, nonempty=True)},
            description=tool.description,
        )
        if protocol == "openai":
            if tool.cache_control is not None:
                raise ProtocolError(
                    "OpenAI cannot represent tool cache control"
                )
            entry["parameters"] = deepcopy(obj(tool.input_schema))
            output.append({**outer, "type": "function", "function": entry})
        else:
            entry["input_schema"] = deepcopy(obj(tool.input_schema))
            output.append(
                optional_fields(entry, cache_control=tool.cache_control)
            )
    return output


def decode_choice(
    value: Any, protocol: str
) -> tuple[dict[str, str] | None, bool | None]:
    """Normalize a wire tool-choice policy without adding restrictions."""
    if value is None:
        return None, None
    if protocol == "openai":
        if isinstance(value, str):
            if value not in {"auto", "none", "required"}:
                raise ProtocolError("Unsupported tool choice")
            return {"type": "any" if value == "required" else value}, None
        value = obj(value)
        function = obj(value.get("function"))
        if (
            set(value) != {"type", "function"}
            or value.get("type") != "function"
            or set(function) != {"name"}
        ):
            raise ProtocolError("Unsupported tool choice fields")
        return {
            "type": "tool",
            "name": string(function.get("name"), nonempty=True),
        }, None
    value = obj(value)
    kind = string(value.get("type"))
    if kind not in {"auto", "none", "any", "tool"}:
        raise ProtocolError("Unsupported tool choice")
    allowed = {"type", "disable_parallel_tool_use"} | (
        {"name"} if kind == "tool" else set()
    )
    if set(value) - allowed:
        raise ProtocolError("Unsupported tool choice fields")
    choice = {"type": kind}
    if kind == "tool":
        choice["name"] = string(value.get("name"), nonempty=True)
    parallel = None
    if "disable_parallel_tool_use" in value:

        parallel = not boolean(value["disable_parallel_tool_use"])
    return choice, parallel


def encode_choice(
    choice: dict[str, str] | None, parallel: bool | None, protocol: str
) -> Any:
    """Encode a portable tool-choice policy for the target protocol."""
    if choice is None and (parallel is None or protocol == "openai"):
        return None
    choice = choice or {"type": "auto"}
    kind = choice.get("type")
    if kind not in {"auto", "none", "any", "tool"} or set(choice) - {
        "type",
        "name",
    }:
        raise ProtocolError("Unsupported canonical tool choice")
    if kind != "tool" and "name" in choice:
        raise ProtocolError("Only named tool choice can have a name")
    if protocol == "openai":
        if kind == "tool":
            return {
                "type": "function",
                "function": {"name": string(choice.get("name"), nonempty=True)},
            }
        return "required" if kind == "any" else kind
    result = deepcopy(choice)
    if kind == "tool":
        string(choice.get("name"), nonempty=True)
    if parallel is not None:
        result["disable_parallel_tool_use"] = not parallel
    return result
