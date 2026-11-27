"""Graph and history visibility controls for each context profile."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from self_context.engine.graph import Graph
from self_context.engine.proxy.native import (
    build_native,
    parse_graph_ops,
    protocol_text,
)
from self_context.engine.proxy.native_ops import _take_folds
from self_context.engine.proxy.settings import (
    ContextProfile,
    ContextSettings,
    use_settings,
)


@pytest.fixture(
    params=[
        ContextProfile.GRAPH_ONLY,
        ContextProfile.FOLD_ONLY,
        ContextProfile.SELF_CONTEXT,
    ]
)
def profile(request):
    """Select one supported combination of graph and visibility controls."""
    with use_settings(ContextSettings.for_profile(request.param)):
        yield request.param


@pytest.fixture
def fold_state():
    """Create the mutable history state consumed by fold operations."""
    return SimpleNamespace(fold_notes={}, folded=set(), n_folds=0)


@pytest.fixture
def interaction_messages():
    """Create one complete native interaction with distinct retained fields."""
    return [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": "unique-original-assistant-content",
            "reasoning_content": "unique-original-reasoning",
            "tool_calls": [
                {
                    "id": "call1",
                    "type": "function",
                    "function": {
                        "name": "unique-original-action",
                        "arguments": '{"query":"unique-original-arguments"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call1",
            "content": "Observation: "
            + "padding " * 20
            + "unique-original-observation " * 100,
        },
    ]


def readback(messages, graph, state):
    """Render the current working context for a fixed checkpoint."""
    result, _ = build_native(
        messages,
        graph,
        0,
        [],
        folded=state.folded,
        notes=state.fold_notes,
        event_checkpoint=True,
        self_info={"window": 10000, "ctx_tokens": 100, "since_graph_change": 4},
    )
    return json.dumps(result)


def test_profile_gates_operations_and_protocol(
    profile, fold_state, interaction_messages
):
    operations = parse_graph_ops(
        '<graph><node op="add" id="x">fact</node>'
        '<node op="fold" turns="1">note</node></graph>'
    )
    assert len(operations) == 2
    remaining = _take_folds(fold_state, operations)
    graph = Graph()
    protocol = protocol_text()
    if profile == ContextProfile.GRAPH_ONLY:
        assert remaining == [operations[0]]
        assert fold_state.folded == set()
        assert fold_state.fold_notes == {}
        graph.add("g", "goal", turn=0, type="goal")
        assert 'op="fold"' not in protocol
        assert "folding" not in protocol
    else:
        assert fold_state.folded == {1}
        assert fold_state.fold_notes
        assert 'op="fold"' in protocol
        if profile == ContextProfile.FOLD_ONLY:
            assert remaining == []
            assert 'op="add"' not in protocol
        else:
            assert remaining == [operations[0]]
    text = readback(interaction_messages, graph, fold_state)
    if profile == ContextProfile.FOLD_ONLY:
        assert "Current working graph:" not in text
        assert "graph last changed" not in text
        assert "[Turn 1 folded by you" in text
    elif profile == ContextProfile.GRAPH_ONLY:
        assert "Current working graph:" in text
        assert "folded by you" not in text


def test_six_operations_respect_profile(profile, fold_state):
    operations = parse_graph_ops(
        '<graph><node op="add" id="f" type="finding">evidence</node>'
        '<node op="edit" id="f">updated evidence</node>'
        '<node op="link" id="f" parents="s"/>'
        '<node op="remove" id="h"/>'
        '<node op="fold" turns="1,2">retained note</node>'
        '<node op="unfold" turns="3"/></graph>'
    )
    assert len(operations) == 6
    fold_state.folded = {3}
    remaining = _take_folds(fold_state, operations)
    if profile == ContextProfile.GRAPH_ONLY:
        assert [operation["op"] for operation in remaining] == [
            "add",
            "edit",
            "link",
            "remove",
        ]
        assert fold_state.folded == {3}
        assert fold_state.fold_notes == {}
        assert fold_state.n_folds == 0
        assert 'op="fold"' not in protocol_text()
    else:
        assert fold_state.folded == {1, 2}
        assert fold_state.n_folds == 2
        assert fold_state.fold_notes
        assert 'op="fold"' in protocol_text()
        assert len(remaining) == (
            0 if profile == ContextProfile.FOLD_ONLY else 4
        )


def test_unfold_restores_complete_original_interaction(
    fold_state, interaction_messages
):
    original = deepcopy(interaction_messages)
    with use_settings(ContextSettings.for_profile(ContextProfile.FOLD_ONLY)):
        _take_folds(
            fold_state,
            parse_graph_ops(
                '<graph><node op="fold" turns="1">retained-evidence-note'
                "</node></graph>"
            ),
        )
        folded = readback(interaction_messages, Graph(), fold_state)
        assert "retained-evidence-note" in folded
        for hidden in (
            "unique-original-assistant-content",
            "unique-original-reasoning",
            "unique-original-action",
            "unique-original-arguments",
            "unique-original-observation",
            "call1",
        ):
            assert hidden not in folded
        assert '"tool_calls"' not in folded
        assert "Current working graph:" not in folded
        assert "graph last changed" not in folded
        _take_folds(
            fold_state,
            parse_graph_ops('<graph><node op="unfold" turns="1"/></graph>'),
        )
        restored = readback(interaction_messages, Graph(), fold_state)
        for retained in (
            "unique-original-assistant-content",
            "unique-original-reasoning",
            "unique-original-action",
            "unique-original-arguments",
            "unique-original-observation",
            "call1",
        ):
            assert retained in restored
        assert interaction_messages == original
        assert "folded by you" not in restored
