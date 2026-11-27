"""The default demo must stay offline and exercise native folding."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from self_context import demo


@pytest.fixture(autouse=True)
def local_proxy_resources():
    """These direct-API checks intentionally never import the gateway."""


def test_readme_examples_match_real_demo_output_and_protocol():
    from self_context.engine.proxy.native_history import fold_turn
    from self_context.resources import resource_root

    root = resource_root()
    readme = (root / "README.md").read_text(encoding="utf-8")
    protocol = (root / "docs/whole-turn-fold.md").read_text(encoding="utf-8")
    outputs = []
    report = demo.run_demo(emit=outputs.append)
    excerpt = (
        readme.split("Actual output excerpt", 1)[1]
        .split("```text\n", 1)[1]
        .split("\n```", 1)[0]
    )
    assert all(line in outputs for line in excerpt.splitlines())
    view = protocol.split("```text\nassistant.content:\n", 1)[1].split(
        "\n```", 1
    )[0]
    lines = ["assistant.content:", *view.splitlines()]
    assert len(lines) == 10
    reply = report["history"][4]
    assert demo.parse_graph_ops("\n".join(lines[1:5])) == demo.parse_graph_ops(
        reply["content"]
    )
    assert json.loads(lines[6]) == reply["tool_calls"]
    notes = demo.fold_notes(demo.parse_graph_ops(reply["content"]))
    placeholder = json.loads("\n".join(lines[8:]))
    assert placeholder == fold_turn(report["history"][2:4], 1, notes[1])
    assert "tool_calls" not in placeholder
    assert set(placeholder) == {"role", "content"}
    assert "git clone https://github.com/XMUDeepLIT/Self-Context.git" in readme
    assert "uv run --no-sync python quick_start.py" in readme
    assert "--fold-scope" not in readme


def test_offline_deterministic_real_graph_and_fold(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline demo attempted network or gateway")

    monkeypatch.setattr("socket.create_connection", forbidden)
    monkeypatch.setattr(httpx.Client, "send", forbidden)
    for key in list(os.environ):
        if any(word in key for word in ("API_KEY", "TOKENIZER", "MODEL_DIR")):
            monkeypatch.delenv(key)
    outputs = []
    first = demo.run_demo(emit=outputs.append)
    again = []
    demo.run_demo(emit=again.append)
    assert outputs == again
    assert first["answer"] == (
        "The River Alder runs through Larkspur, Mira Vale's birthplace."
    )
    graph = first["graph"]
    assert graph.nodes["s1"].status == "done"
    assert graph.nodes["s1"].v == 2
    assert graph.nodes["f3"].parents == ["f2"]
    assert graph.nodes["f2"].parents == ["f1"]
    assert first["folds"][0]["before"] > first["folds"][0]["after"]
    # History is retained losslessly; folding affects the actor's request only.
    assert demo.DOCUMENTS["archive:vale"] in [
        message["content"] for message in first["history"]
    ]
    assert sum(output.startswith("<graph>") for output in outputs) == 3
    assert "not model tokens" in "\n".join(outputs)
    assert first["usage"] == {}


def test_fold_token_estimate_uses_native_size_on_same_requests(monkeypatch):
    from self_context.engine.proxy import native

    size = native._size
    requests = []

    def record_size(messages):
        requests.append(messages)
        return size(messages)

    monkeypatch.setattr(native, "_size", record_size)
    output = []
    report = demo.run_demo(emit=output.append)
    assert len(requests) == 2
    before, after = requests
    fold = report["folds"][0]
    assert fold["before"] == demo._characters(before)
    assert fold["after"] == demo._characters(after)
    assert fold["estimated_tokens_before"] == math.ceil(size(before) / 4)
    assert fold["estimated_tokens_after"] == math.ceil(size(after) / 4)
    assert fold["estimated_tokens_before"] > fold["estimated_tokens_after"]
    assert fold["token_estimate_basis"] == "ceil(native._size(messages) / 4)"
    assert "character-based estimate" in "\n".join(output)
    assert "NOT model tokenizer or billed tokens" in "\n".join(output)


def test_root_runner_without_keys_or_gateway(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = {
        key: value
        for key, value in os.environ.items()
        if not any(
            part in key for part in ("API_KEY", "TOKENIZER", "MODEL_DIR")
        )
    }
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, str(root / "quick_start.py")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "offline mock (no network)" in result.stdout
    assert "River Alder" in result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_live_request_tool_loop_with_mock_transport(provider):
    actor = demo.MockBackend()
    requests = []

    def handle(request):
        requests.append(request)
        payload = json.loads(request.content)
        assert payload["model"] == "test-model"
        assert payload["tools"][0]
        assert len(requests) <= 3
        reply = actor(payload["messages"])
        if provider == "openai":
            assert request.url.path == "/v1/chat/completions"
            assert request.headers["authorization"] == "Bearer test-key"
            message = {
                "role": "assistant",
                "content": reply.text,
                "tool_calls": reply.calls,
            }
            data = {
                "choices": [{"message": message}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        else:
            assert request.url.path == "/v1/messages"
            assert request.headers["x-api-key"] == "test-key"
            assert request.headers["anthropic-version"] == "2023-06-01"
            assert "WORKING GRAPH" in payload["system"]
            blocks = [{"type": "text", "text": reply.text}] + [
                {
                    "type": "tool_use",
                    "id": call["id"],
                    "name": call["function"]["name"],
                    "input": json.loads(call["function"]["arguments"]),
                }
                for call in reply.calls
            ]
            data = {
                "content": blocks,
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "cache_read_input_tokens": 2,
                },
            }
        return httpx.Response(200, json=data)

    backend = demo.HTTPBackend(
        "https://example.invalid/v1",
        "test-model",
        provider,
        "test-key",
        transport=httpx.MockTransport(handle),
    )
    output = []
    report = demo.run_demo(backend, emit=output.append)
    assert len(requests) == 3
    assert report["usage"]["input"] == 30
    assert report["usage"]["output"] == 15
    third = json.loads(requests[2].content)
    assert "folded by you" in str(third["messages"])
    assert "Archive marginalia" not in str(third["messages"])
    assert "API-reported usage (tokens)" in output[-1]
    if provider == "anthropic":
        assert report["usage"]["cache_read"] == 6
        second = json.loads(requests[1].content)
        assert any(
            block["type"] == "tool_result"
            for message in second["messages"]
            for block in message["content"]
        )


def test_demo_live_options_require_both_and_propagate_errors():
    with pytest.raises(SystemExit) as error:
        demo.main(["--model", "x"])
    assert error.value.code == 2

    def reject(request):
        return httpx.Response(401, json={"error": "unauthorized"})

    backend = demo.HTTPBackend(
        "https://example.invalid/v1",
        "x",
        "openai",
        "",
        transport=httpx.MockTransport(reject),
    )
    with pytest.raises(httpx.HTTPStatusError):
        demo.run_demo(backend, emit=lambda _: None)


def test_demo_rejects_fake_or_failed_fold():
    actor = demo.MockBackend()

    def no_fold(messages):
        reply = actor(messages)
        if actor.turn == 2:
            reply.text = reply.text.replace('turns="1"', 'turns="99"')
        return reply

    with pytest.raises(RuntimeError, match="did not reduce"):
        demo.run_demo(no_fold, emit=lambda _: None)
