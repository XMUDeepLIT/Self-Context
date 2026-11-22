"""Offline policy regressions; all HTTP traffic stays on unit-test loopback servers."""

import http.client
import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from self_context import window_count as count
from self_context import window_gate as gate

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def local_gate(monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    requests = []
    replies = []

    class Upstream(BaseHTTPRequestHandler):

        def log_message(self, *args):
            pass

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, dict(self.headers), json.loads(raw)))
            status, payload = replies.pop(0)
            self.send_response(status)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            requests.append((self.path, dict(self.headers), None))
            payload = b'{"data":[{"id":"model","max_model_len":262144},{"id":"other"}]}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    server = ThreadingHTTPServer(("127.0.0.1", 0), gate.Handler)
    monkeypatch.setattr(
        gate,
        "CFG",
        dict(
            gate.CFG,
            upstream=f"http://127.0.0.1:{upstream.server_port}/v1",
            tokenizer="mock",
            priority="test-priority",
            window=131072,
        ),
    )
    monkeypatch.setattr(gate, "STATS", dict.fromkeys(gate.STATS, 0))
    monkeypatch.setattr(gate, "TRACE_FULL", None)
    monkeypatch.setattr(gate, "count_tokens", lambda *_: 263)
    threads = [
        threading.Thread(target=s.serve_forever, daemon=True)
        for s in (upstream, server)
    ]
    for thread in threads:
        thread.start()

    def call(body=None, method="POST", raw=None):
        conn = http.client.HTTPConnection(
            "127.0.0.1", server.server_port, timeout=5
        )
        conn.request(
            method,
            "/v1/models" if method == "GET" else "/v1/chat/completions",
            body=raw if raw is not None else json.dumps(body),
            headers={"Authorization": "Bearer UNIT_SECRET"},
        )
        response = conn.getresponse()
        result = response.status, response.read()
        conn.close()
        return result

    yield call, requests, replies
    for s in (server, upstream):
        s.shutdown()
        s.server_close()
    for thread in threads:
        thread.join()


def reply(p=263, c=1, finish="stop", status=200):
    return (
        status,
        json.dumps(
            {
                "usage": {"prompt_tokens": p, "completion_tokens": c},
                "choices": [
                    {"finish_reason": finish, "message": {"content": "mock"}}
                ],
            }
        ).encode(),
    )


def test_precheck_and_native_error(local_gate, monkeypatch):
    call, requests, _ = local_gate
    monkeypatch.setattr(gate, "count_tokens", lambda *_: 131073)
    status, payload = call({"messages": []})
    assert status == 400
    assert json.loads(payload) == count.error_body(131073, 0, 131072)
    assert not requests
    assert gate.STATS["rejected_pre"] == 1
    monkeypatch.setattr(gate, "count_tokens", lambda *_: 263)
    status, payload = call({"messages": [], "max_tokens": 131000})
    assert status == 400
    assert json.loads(payload) == count.error_body(263, 131000, 131072)
    assert not requests


def test_missing_limit_fill_263_and_priority(local_gate):
    call, requests, replies = local_gate
    replies.append(reply())
    assert call({"messages": []}) == reply()
    path, headers, body = requests[0]
    assert path == "/v1/chat/completions"
    assert headers["x-router-priority"] == "test-priority"
    assert headers["Authorization"] == "Bearer UNIT_SECRET"
    assert body["max_tokens"] == 131072 - 263
    assert gate.STATS["filled_max_tokens"] == gate.STATS["forwarded"] == 1


@pytest.mark.parametrize(
    "completion,finish", [(130809, "stop"), (130808, "length")]
)
def test_refill_and_full_trace(
    local_gate, monkeypatch, tmp_path, completion, finish
):
    call, requests, replies = local_gate
    trace = tmp_path / "trace.jsonl"
    monkeypatch.setattr(gate, "TRACE_FULL", str(trace))
    replies.extend([reply(264, completion, finish), reply(264)])
    assert call({"messages": []}) == reply(264)
    assert [r[2]["max_tokens"] for r in requests] == [130809, 130808]
    assert gate.STATS["refilled"] == gate.STATS["forwarded"] == 1
    records = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [r["event"] for r in records] == [
        "upstream_request",
        "upstream_response",
    ] * 2
    assert records[0]["id"] == records[1]["id"] != records[2]["id"]
    assert json.loads(records[2]["body"])["max_tokens"] == 130808
    assert "UNIT_SECRET" not in trace.read_text()
    assert "Authorization" not in trace.read_text()


def test_postcheck_explicit_and_filled(local_gate):
    call, requests, replies = local_gate
    replies.append(reply(131070))
    status, payload = call({"messages": [], "max_tokens": 10})
    assert status == 400
    assert json.loads(payload) == count.error_body(131070, 10, 131072)
    replies.append(reply(131073))
    status, payload = call({"messages": []})
    assert status == 400
    assert json.loads(payload) == count.error_body(131073, 0, 131072)
    assert gate.STATS["rejected_post"] == 2
    assert len(requests) == 2


def test_count_failure_falls_through_and_trace_failure_is_inert(
    local_gate, monkeypatch, tmp_path
):
    call, _, replies = local_gate

    def fail(*_):
        raise ValueError("mock")

    monkeypatch.setattr(gate, "count_tokens", fail)
    monkeypatch.setattr(gate, "TRACE_FULL", str(tmp_path))
    replies.append(reply())
    assert call({"messages": []}) == reply()
    assert gate.STATS["count_failed"] == gate.STATS["forwarded"] == 1
    assert gate.STATS["filled_max_tokens"] == 0


def test_models_bad_json_non200(local_gate):
    call, requests, replies = local_gate
    status, payload = call(method="GET")
    assert status == 200
    assert json.loads(payload)["data"] == [
        {"id": "model", "max_model_len": 131072},
        {"id": "other"},
    ]
    assert call(raw=b"not json") == (400, b'{"error":"bad json"}')
    replies.append((429, b'{"error":"mock busy"}'))
    assert call({"max_tokens": 2}) == (429, b'{"error":"mock busy"}')
    assert gate.STATS["non200"] == gate.STATS["forwarded"] == 1
    assert len(requests) == 2


def test_count_native_arguments_and_template_kwargs(monkeypatch):
    captured = {}

    class Tokenizer:

        def apply_chat_template(self, messages, **kwargs):
            captured.update(messages=messages, **kwargs)
            return {"input_ids": list(range(263))}

    monkeypatch.setitem(count._TOKENIZERS, "mock", Tokenizer())
    body = {
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "run", "arguments": '{"x":1}'}}
                ],
            }
        ],
        "tools": [{"type": "function"}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    assert count.count_tokens("mock", body) == 263
    assert captured["messages"][0]["tool_calls"][0]["function"][
        "arguments"
    ] == {"x": 1}
    assert (
        body["messages"][0]["tool_calls"][0]["function"]["arguments"]
        == '{"x":1}'
    )
    assert captured["tools"] == body["tools"]
    assert captured["enable_thinking"] is False
    assert captured["add_generation_prompt"] is captured["tokenize"] is True
    assert (
        count.max_completion({"max_completion_tokens": 7, "max_tokens": 8}) == 7
    )
    assert count.maybe_oversize(129062, {"max_tokens": 10}, 131072)
    assert not count.maybe_oversize(129061, {"max_tokens": 10}, 131072)
    assert count.error_body(131072, 0, 131072) is None


def test_https_transport_without_network(monkeypatch):
    calls = []

    class Connection:

        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

        def request(self, *args, **kwargs):
            calls.append((args, kwargs))

        def getresponse(self):
            return type(
                "Response", (), {"status": 200, "read": lambda _: b"{}"}
            )()

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(gate.http.client, "HTTPSConnection", Connection)
    monkeypatch.setattr(
        gate, "CFG", dict(gate.CFG, upstream="https://example.invalid/v1")
    )
    handler = object.__new__(gate.Handler)
    handler.headers = {}
    assert handler._upstream("GET", "/models", None) == (200, b"{}")
    assert calls[0][0] == ("example.invalid", 443)
    assert calls[1][0] == ("GET", "/v1/models")
    assert calls[-1] == "closed"


def test_help_has_no_heavy_imports():
    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "importtime",
            "-m",
            "self_context.window_gate",
            "--help",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    imports = {
        line.rsplit("|", 1)[-1].strip() for line in result.stderr.splitlines()
    }
    assert "transformers" not in imports
    assert "numpy" not in imports
    assert result.returncode == 0, result.stderr
    assert "--trace-full" in result.stdout
    assert "/fs/" not in result.stdout


def test_tokenizer_loaded_before_listen(monkeypatch):
    events = []
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate",
            "--upstream",
            "http://example.invalid/v1",
            "--tokenizer",
            "mock",
        ],
    )
    monkeypatch.setattr(
        gate, "count_tokens", lambda *_: events.append("loaded")
    )

    class Server:

        def __init__(self, *args):
            events.append("listen")

        def serve_forever(self):
            events.append("serve")

    monkeypatch.setattr(gate, "ThreadingHTTPServer", Server)
    monkeypatch.setattr(gate, "CFG", dict(gate.CFG))
    gate.main()
    assert events == ["loaded", "listen", "serve"]


def test_help_is_lazy_and_portable():
    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "importtime",
            "scripts/serve_window_gate.py",
            "--help",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    imports = {
        line.rsplit("|", 1)[-1].strip().split(".", 1)[0]
        for line in result.stderr.splitlines()
    }
    assert not imports.intersection({"transformers", "numpy", "torch"})
    assert result.returncode == 0, result.stderr
    assert "--upstream" in result.stdout and "--tokenizer" in result.stdout
    assert "/fs/" not in result.stdout and "8700" not in result.stdout


def test_upstream_failure_and_refill_failure(local_gate, monkeypatch):
    call, _, _ = local_gate
    calls = []

    def failed(self, method, path, raw):
        calls.append(json.loads(raw))
        raise OSError("mock offline")

    monkeypatch.setattr(gate.Handler, "_upstream", failed)
    status, payload = call({"messages": []})
    assert status == 502
    assert json.loads(payload) == {
        "error": {
            "message": "window_gate: upstream failed: OSError: mock offline",
            "type": "upstream_error",
        }
    }
    assert gate.STATS["upstream_errors"] == 1
    assert gate.STATS["forwarded"] == 0

    def refill_failed(self, method, path, raw):
        calls.append(json.loads(raw))
        if len(calls) == 2:
            return reply(264, 130809)
        raise OSError("mock refill offline")

    monkeypatch.setattr(gate.Handler, "_upstream", refill_failed)
    assert call({"messages": []})[0] == 502
    assert gate.STATS["upstream_errors"] == 2
    assert gate.STATS["refilled"] == 1
    assert gate.STATS["forwarded"] == 0


def test_legacy_refill_accounting_non200(local_gate):
    call, _, replies = local_gate
    replies.extend([reply(264, 130809), (503, b'{"error":"mock"}')])
    assert call({"messages": []}) == (503, b'{"error":"mock"}')
    assert gate.STATS["requests"] == 1
    assert (
        gate.STATS["refilled"]
        == gate.STATS["forwarded"]
        == gate.STATS["non200"]
        == 1
    )
