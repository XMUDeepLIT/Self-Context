"""Atomic history management over assistant content, calls, and results."""

import asyncio
from copy import deepcopy
from dataclasses import replace

import pytest

from self_context.demo import run_demo
from self_context.engine.graph import Graph
from self_context.engine.proxy.native import build_native, parse_graph_ops
from self_context.engine.proxy.native_history import originals_key
from self_context.engine.proxy.native_ops import _take_folds
from self_context.engine.proxy.native_protocol import protocol_text
from self_context.engine.proxy.session import Session
from self_context.engine.proxy.settings import (
    ContextSettings,
    NodeGuidance,
    use_settings,
)
from self_context.protocols import codec_for
from self_context.providers.native_anthropic import NativeSidecar


def policy(**kwargs):
    return replace(
        ContextSettings.for_profile("self_context"),
        **kwargs,
    )


def history():
    return [
        {"role": "system", "content": "SYSTEM"},
        {"role": "user", "content": "TASK"},
        {
            "role": "assistant",
            "content": "PRIVATE thought and action",
            "reasoning_content": "PRIVATE reasoning",
            "tool_calls": [
                {
                    "id": key,
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": '{"q":"PRIVATE"}',
                    },
                }
                for key in ("one", "two")
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "two",
            "content": "PRIVATE result two" * 100,
        },
        {
            "role": "tool",
            "tool_call_id": "one",
            "content": "PRIVATE result one" * 100,
        },
        {"role": "assistant", "content": "second raw assistant"},
        {"role": "user", "content": "second observation"},
    ]


def build(messages, folded=(), notes=None, **kwargs):
    return build_native(
        messages, Graph(), 0, [], folded=set(folded), notes=notes, **kwargs
    )[0]


def test_scope_hides_entire_unit_preserves_slots_graph_and_originals():
    messages = history()
    before = deepcopy(messages)
    graph = Graph()
    graph.add("g", "retained graph", turn=0, type="goal")
    graph_before = deepcopy(graph)
    with use_settings(policy()):
        view, _ = build_native(
            messages, graph, 0, [], folded={1}, notes={1: "evidence"}
        )
    assert messages == before
    assert graph == graph_before
    assert view[0]["content"].startswith("SYSTEM")
    assert view[1] == messages[1]
    placeholder = view[2]
    assert set(placeholder) == {"role", "content"}
    assert placeholder["role"] == "assistant"
    assert "evidence" in placeholder["content"]
    assert "PRIVATE" not in str(view)
    assert view[3:5] == messages[5:]
    assert "t1 [folded]" in view[-1]["content"]
    assert "t2:" in view[-1]["content"]
    assert sum(m["role"] == "assistant" for m in view) == 2
    assert "retained graph" in view[-1]["content"]


def test_latest_turn_and_multiple_targets_keep_one_slot_each():
    with use_settings(policy()):
        view = build(history(), {1, 2})
    assert [m["role"] for m in view] == [
        "system",
        "user",
        "assistant",
        "assistant",
        "user",
    ]
    assert "Turn 1 folded" in view[2]["content"]
    assert "Turn 2 folded" in view[3]["content"]
    assert "No summary supplied" in view[3]["content"]


def test_unfold_via_real_parser_restores_raw_cache_without_tool_execution():
    messages = history()
    raw = (
        messages[2]["content"] + '<graph><node id="f">raw graph</node></graph>'
    )
    originals = {
        originals_key(messages[2]["content"], messages[2]["tool_calls"]): raw
    }
    before = deepcopy((messages, originals))
    session = Session("test", "self_context", Graph(), 0, 0)
    with use_settings(policy()):
        _take_folds(
            session,
            parse_graph_ops(
                '<graph><node op="fold" turns="1">note</node></graph>'
            ),
        )
        folded_view = build(
            messages, session.folded, session.fold_notes, originals=originals
        )
        assert "PRIVATE" not in str(folded_view)
        _take_folds(
            session,
            parse_graph_ops('<graph><node op="unfold" turns="1"/></graph>'),
        )
        restored = build(messages, session.folded, originals=originals)
        reference = build(messages, originals=originals)
    assert restored == reference
    assert restored[2] == dict(messages[2], content=raw)
    assert restored[3:5] == messages[3:5]
    assert (messages, originals) == before


@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "wrong",
        "duplicate_result",
        "duplicate_call",
        "empty_call",
        "empty_result",
        "orphan",
    ],
)
def test_refuse_incomplete_or_nonunique_native_pairing(kind):
    messages = history()
    if kind == "missing":
        del messages[3]
    elif kind == "wrong":
        messages[3]["tool_call_id"] = "wrong"
    elif kind == "duplicate_result":
        messages.insert(3, deepcopy(messages[3]))
    elif kind == "duplicate_call":
        messages[2]["tool_calls"].append(deepcopy(messages[2]["tool_calls"][0]))
    elif kind == "empty_call":
        messages[2]["tool_calls"][0].pop("id")
    elif kind == "empty_result":
        messages[3].pop("tool_call_id")
    else:
        messages[2].pop("tool_calls")
    before = deepcopy(messages)
    with (
        use_settings(policy()),
        pytest.raises(ValueError, match="uniquely paired"),
    ):
        build(messages, {1})
    assert messages == before


def test_text_react_notes_limit_and_nonassistant_refusal():
    messages = history()[:2] + history()[5:]
    with use_settings(policy()):
        view = build(messages, {1}, {1: "  " + "n" * 900 + "\n"})
        assert "n" * 400 in view[2]["content"]
        assert "n" * 401 not in view[2]["content"]
        assert "second raw" not in str(view)
        with pytest.raises(ValueError, match="non-assistant"):
            build(
                messages[:2] + [{"role": "user", "content": "do not hide"}], {0}
            )


@pytest.mark.parametrize("profile", ["self_context", "fold_only", "graph_only"])
@pytest.mark.parametrize("guidance", list(NodeGuidance))
def test_protocol_scope_is_consistent_for_all_guidance_families(
    profile, guidance
):
    settings = replace(
        ContextSettings.for_profile(profile),
        node_guidance=guidance,
    )
    with use_settings(settings):
        text = protocol_text()
    if profile != "graph_only":
        assert "one assistant summary note" in text
        assert "400 characters" in text
        assert "one-line stub" not in text
        assert "brings a result back" not in text
        assert "replaces the selected turns' results" not in text


def test_anthropic_signed_reasoning_multitool_fold_and_unfold():
    incoming = {
        "model": "actor",
        "max_tokens": 100,
        "system": [{"type": "text", "text": "SYSTEM"}],
        "messages": [
            {"role": "user", "content": "TASK"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "PRIVATE thinking",
                        "signature": "signed",
                    },
                    {"type": "text", "text": "PRIVATE text"},
                    {
                        "type": "tool_use",
                        "id": "one",
                        "name": "lookup",
                        "input": {"q": "PRIVATE"},
                    },
                    {
                        "type": "tool_use",
                        "id": "two",
                        "name": "lookup",
                        "input": {"q": "PRIVATE"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "two",
                        "content": "PRIVATE two",
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "one",
                        "content": "PRIVATE one",
                    },
                ],
            },
        ],
    }
    before = deepcopy(incoming)
    sidecar = NativeSidecar(
        incoming, codec_for("anthropic").decode_request(incoming)
    )
    core = sidecar.core_request()

    def native_view(folded):
        view = dict(core, messages=build(core["messages"], folded))
        return sidecar.restore_request(
            codec_for("anthropic").encode_request(
                codec_for("openai").decode_request(view)
            )
        )

    with use_settings(policy()):
        folded = native_view({1})
        restored = native_view(set())
    assistant = next(m for m in folded["messages"] if m["role"] == "assistant")
    assert len(assistant["content"]) == 1
    assert assistant["content"][0]["type"] == "text"
    assert "PRIVATE" not in str(folded)
    raw_assistant = next(
        m for m in restored["messages"] if m["role"] == "assistant"
    )
    assert raw_assistant == incoming["messages"][1]
    assert incoming == before


def test_native_turn_number_does_not_shift_with_folded_slots():
    with use_settings(policy(node_guidance=NodeGuidance.OPTIONAL_FACTS)):
        raw = build(history())
        folded = build(history(), {1, 2})
    assert "Turn 3." in raw[-1]["content"]
    assert "Turn 3." in folded[-1]["content"]


@pytest.mark.parametrize("role", ["system", "developer"])
def test_turn_scope_refuses_dynamic_privileged_instruction_units(role):
    messages = history()
    messages.insert(4, {"role": role, "content": "new protected instruction"})
    before = deepcopy(messages)
    with (
        use_settings(policy()),
        pytest.raises(ValueError, match="system or developer"),
    ):
        build(messages, {1})
    assert messages == before


def test_ordinary_demo_uses_whole_turn_history_management():
    assert run_demo(emit=lambda _: None)["folds"]


def test_concurrent_requests_keep_fold_state_isolated():
    async def request(folded):
        with use_settings(policy()):
            await asyncio.sleep(0)
            return build(history(), folded)

    async def run():
        return await asyncio.gather(request({1}), request(set()))

    folded, raw = asyncio.run(run())
    assert "PRIVATE" not in str(folded)
    assert raw[2:5] == history()[2:5]
