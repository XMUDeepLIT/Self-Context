"""A tiny real graph/fold tool loop, offline unless explicitly requested."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx

from self_context.engine.graph import Graph
from self_context.engine.proxy import native
from self_context.engine.proxy.native import (
    build_native,
    fold_notes,
    parse_graph_ops,
    split_folds,
    strip_graph_block,
)
from self_context.engine.proxy.settings import (
    ContextSettings,
    use_settings,
)
from self_context.engine.serialize import serialize_graph2

TASK = (
    "Which river runs through the birthplace of astronomer Mira Vale? "
    "The supplied catalog identifies archive:vale as her biography. "
    "Retrieve that biography, then the city record it names, then answer."
)
DOCUMENTS = {
    "archive:vale": (
        "Biography: Mira Vale was born in Larkspur. "
        "Consult archive:larkspur for its river.\n"
        + "Archive marginalia: the observatory logged clear skies.\n" * 120
    ),
    "archive:larkspur": "City record: Larkspur stands on the River Alder.",
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "retrieve",
            "description": "Read a local archive document by its identifier.",
            "parameters": {
                "type": "object",
                "properties": {"document": {"type": "string"}},
                "required": ["document"],
                "additionalProperties": False,
            },
        },
    }
]
SYSTEM = (
    "Solve the archive question in exactly three replies: two retrieve tool "
    "calls, then a final answer. Use only supplied evidence. On reply 1 add "
    "subgoal s1 and a finding f1 citing the supplied catalog. On reply 2 "
    "record the biography finding f2, then fold turn 1 with a short evidence "
    "note and retrieve the city record. On reply 3 add the river finding f3, "
    "mark s1 done, and answer. Write native <graph><node .../></graph> "
    "operations before each tool call or answer. Do not use a commit wrapper."
)


@dataclass
class Reply:
    """Provider-neutral assistant content and native function calls."""

    text: str
    calls: list[dict] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


def _call(document: str, turn: int) -> dict:
    return {
        "id": f"call_{turn}",
        "type": "function",
        "function": {
            "name": "retrieve",
            "arguments": json.dumps({"document": document}),
        },
    }


class MockBackend:
    """Deterministic in-process actor; still uses the real tool/graph loop."""

    def __init__(self):
        """Start a fresh three-turn script."""
        self.turn = 0

    def __call__(self, messages: list[dict]) -> Reply:
        """Produce operations and a call based on observed tool responses."""
        self.turn += 1
        if self.turn == 1:
            return Reply(
                '<graph><node op="add" id="s1" type="subgoal" '
                'parents="g" status="active">Trace birthplace to river.</node>'
                '<node op="add" id="f1" type="finding" parents="s1" '
                'source="supplied catalog">Biography is archive:vale.</node>'
                "</graph>",
                [_call("archive:vale", 1)],
            )
        if self.turn == 2:
            if "Mira Vale was born in Larkspur" not in str(messages):
                raise RuntimeError(
                    "Biography tool response did not reach actor"
                )
            return Reply(
                '<graph><node op="add" id="f2" type="finding" '
                'parents="f1" source="archive:vale">Mira Vale was born '
                'in Larkspur.</node><node op="fold" turns="1">'
                "archive:vale: birthplace Larkspur; retained in f2.</node>"
                "</graph>",
                [_call("archive:larkspur", 2)],
            )
        if "folded by you" not in str(messages):
            raise RuntimeError("Native history folding did not reach actor")
        if DOCUMENTS["archive:larkspur"] not in str(messages):
            raise RuntimeError("City tool response did not reach actor")
        return Reply(
            '<graph><node op="add" id="f3" type="finding" parents="f2" '
            'source="archive:larkspur">Larkspur stands on the River Alder.'
            '</node><node op="edit" id="s1" status="done"/></graph>'
            "The River Alder runs through Larkspur, Mira Vale's birthplace."
        )


class HTTPBackend:
    """Explicit live OpenAI/Anthropic HTTP transport with reported usage."""

    def __init__(
        self,
        upstream: str,
        model: str,
        provider: str,
        api_key: str,
        *,
        transport=None,
    ):
        """Configure an explicit live endpoint or an injected test transport."""
        if provider not in {"openai", "anthropic"}:
            raise ValueError("provider must be openai or anthropic")
        parsed = urlsplit(upstream)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "--upstream must be a credential-free HTTP(S) API base"
            )
        if parsed.path.rstrip("/").endswith(("/messages", "/chat/completions")):
            raise ValueError(
                "--upstream is an API base, not a completion endpoint"
            )
        self.upstream = upstream.rstrip("/")
        self.model, self.provider, self.api_key = model, provider, api_key
        self.transport = transport

    def __call__(self, messages: list[dict]) -> Reply:
        """Make one HTTP request without automatic paid retries."""
        if self.provider == "openai":
            payload = {
                "model": self.model,
                "messages": messages,
                "tools": TOOLS,
                "temperature": 0,
                "max_tokens": 2048,
            }
            headers = {"Authorization": f"Bearer {self.api_key}"}
            endpoint = "/chat/completions"
        else:
            system, converted = _anthropic_messages(messages)
            payload = {
                "model": self.model,
                "system": system,
                "messages": converted,
                "max_tokens": 2048,
                "temperature": 0,
                "tools": [
                    {
                        "name": "retrieve",
                        "description": TOOLS[0]["function"]["description"],
                        "input_schema": TOOLS[0]["function"]["parameters"],
                    }
                ],
            }
            headers = {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            }
            endpoint = "/messages"
        # No retries: never silently multiply billed requests.
        with httpx.Client(transport=self.transport, timeout=60) as client:
            response = client.post(
                self.upstream + endpoint, json=payload, headers=headers
            )
            response.raise_for_status()
            data = response.json()
        usage = data.get("usage") or {}
        if self.provider == "openai":
            message = data["choices"][0]["message"]
            return Reply(
                message.get("content") or "",
                message.get("tool_calls") or [],
                {
                    name: usage[key]
                    for name, key in (
                        ("input", "prompt_tokens"),
                        ("output", "completion_tokens"),
                    )
                    if key in usage
                },
            )
        blocks = data["content"]
        return Reply(
            "\n".join(b["text"] for b in blocks if b["type"] == "text"),
            [
                {
                    "id": b["id"],
                    "type": "function",
                    "function": {
                        "name": b["name"],
                        "arguments": json.dumps(b["input"]),
                    },
                }
                for b in blocks
                if b["type"] == "tool_use"
            ],
            {
                name: usage[key]
                for name, key in (
                    ("input", "input_tokens"),
                    ("output", "output_tokens"),
                    ("cache_read", "cache_read_input_tokens"),
                    ("cache_creation", "cache_creation_input_tokens"),
                )
                if key in usage
            },
        )


def _anthropic_messages(messages):
    system, result = [], []
    for message in messages:
        role = message["role"]
        if role == "system":
            system.append(message["content"])
            continue
        blocks = []
        if role == "tool":
            role = "user"
            blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": message["tool_call_id"],
                    "content": message["content"],
                }
            )
        else:
            if message.get("content"):
                blocks.append({"type": "text", "text": message["content"]})
            for call in message.get("tool_calls", []):
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["function"]["name"],
                        "input": json.loads(call["function"]["arguments"]),
                    }
                )
        if result and result[-1]["role"] == role:
            result[-1]["content"].extend(blocks)
        else:
            result.append({"role": role, "content": blocks})
    return "\n".join(system), result


def _characters(messages):
    return len(json.dumps(messages, ensure_ascii=False, sort_keys=True))


def run_demo(backend: Callable | None = None, *, emit=print) -> dict:
    """Run three actor turns using native graph parsing and history folding.

    No gateway, tokenizer, checkpoint, credential, file write or socket is
    needed. Reports exact serialized request characters and an explicitly
    character-based token estimate, never tokenizer or billed token counts.
    """
    backend = backend or MockBackend()
    graph = Graph()
    graph.add("g", TASK, turn=0, type="goal")
    history = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": TASK},
    ]
    folded, notes, usage, folds = set(), {}, {}, []
    settings = ContextSettings.for_profile("self_context")
    emit(
        "Self-Context demo | "
        + (
            "offline mock (no network)"
            if isinstance(backend, MockBackend)
            else "LIVE API (may incur charges)"
        )
    )
    emit("Task: " + TASK)
    with use_settings(settings):
        for turn in range(1, 4):
            messages, _ = build_native(
                history, graph, 0, [], folded=folded, notes=notes
            )
            reply = backend(messages)
            for key, value in reply.usage.items():
                usage[key] = usage.get(key, 0) + value
            ops = parse_graph_ops(reply.text)
            graph_ops, fold, unfold = split_folds(ops)
            errors = graph.apply(graph_ops, turn)
            if errors:
                raise RuntimeError(f"Actor graph operation failed: {errors}")
            if fold or unfold:
                # Compare identical history AND graph; only folding changes.
                before, _ = build_native(
                    history, graph, 0, [], folded=folded, notes=notes
                )
                folded = (folded | fold) - unfold
                notes.update(fold_notes(ops))
                after, _ = build_native(
                    history, graph, 0, [], folded=folded, notes=notes
                )
                old, new = _characters(before), _characters(after)
                if fold and not new < old:
                    raise RuntimeError(
                        "Fold did not reduce native request context"
                    )
                # Native _size measures content/tool-call characters,
                # not tokens. Reuse this private core helper intentionally.
                # Keep that core helper unchanged; use an explicit demo-only
                # four-characters-per-token approximation on the SAME requests.
                # pylint: disable-next=protected-access
                estimated_before = math.ceil(native._size(before) / 4)
                # pylint: disable-next=protected-access
                estimated_after = math.ceil(native._size(after) / 4)
                folds.append(
                    {
                        "before": old,
                        "after": new,
                        "estimated_tokens_before": estimated_before,
                        "estimated_tokens_after": estimated_after,
                        "token_estimate_basis": (
                            "ceil(native._size(messages) / 4)"
                        ),
                    }
                )
                emit(
                    f"Fold turn {",".join(map(str, sorted(fold)))}: "
                    f"{old} -> {new} serialized context characters "
                    "(exact character count; not model tokens)"
                )
                emit(
                    f"Estimated context tokens: {estimated_before} -> "
                    f"{estimated_after} (character-based estimate: "
                    "ceil(native._size / 4); NOT model tokenizer "
                    "or billed tokens)"
                )
            assistant = {"role": "assistant", "content": reply.text}
            if reply.calls:
                assistant["tool_calls"] = reply.calls
            history.append(assistant)
            if turn < 3:
                if len(reply.calls) != 1:
                    raise RuntimeError(
                        "Expected exactly one retrieve call on turns 1 and 2"
                    )
                call = reply.calls[0]
                function = call["function"]
                if function["name"] != "retrieve":
                    raise ValueError("Only the local retrieve tool is allowed")
                document = json.loads(function["arguments"])["document"]
                if document not in DOCUMENTS:
                    raise ValueError(f"Unknown local document: {document}")
                observation = DOCUMENTS[document]
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": observation,
                    }
                )
                emit(
                    f"Turn {turn}: retrieve({document}) -> "
                    f"{len(observation)} characters"
                )
            else:
                if reply.calls:
                    raise RuntimeError("Expected a final answer on turn 3")
                answer = strip_graph_block(reply.text).strip()
                if not answer:
                    raise RuntimeError("Actor returned no final answer")
                emit("Turn 3: answer")
            emit(serialize_graph2(graph))
    if not folds:
        raise RuntimeError("Actor never folded the long observation")
    emit("Answer: " + answer)
    if usage:
        emit(
            "API-reported usage (tokens): " + json.dumps(usage, sort_keys=True)
        )
    elif isinstance(backend, MockBackend):
        emit("Usage: offline mock; no model tokens or API charges.")
    else:
        emit("Usage: upstream did not report token usage; no estimate made.")
    return {
        "answer": answer,
        "graph": graph,
        "folds": folds,
        "history": history,
        "usage": usage,
    }


def main(argv=None):
    """Run offline by default; an upstream URL opts into paid calls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream",
        help="Live API base including /v1; opts into network/charges",
    )
    parser.add_argument("--model", help="Live upstream model identifier")
    parser.add_argument(
        "--provider", choices=("openai", "anthropic"), default="openai"
    )
    args = parser.parse_args(argv)
    if bool(args.upstream) != bool(args.model):
        parser.error("--upstream and --model must be supplied together")
    try:
        backend = None
        if args.upstream:
            key = os.environ.get("MODEL_API_KEY") or os.environ.get(
                "ANTHROPIC_API_KEY"
                if args.provider == "anthropic"
                else "OPENAI_API_KEY",
                "",
            )
            backend = HTTPBackend(args.upstream, args.model, args.provider, key)
        run_demo(backend)
    except (ValueError, RuntimeError, KeyError, httpx.HTTPError) as exc:
        parser.exit(1, f"Demo failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
