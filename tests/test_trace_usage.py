"""Missing model usage is unknown, never a measured/free zero token total."""

import gzip
import json

import pytest

from self_context.providers.stream_record import StreamEvidence
from self_context.traces import check_full_trace


def row(raws, bodies=None):
    return {
        "session_id": "actual",
        "request_in_new": [{"role": "user", "content": "task"}],
        "upstream_bodies": [
            {"messages": [{"role": "user", "content": "task"}]} for _ in raws
        ]
        if bodies is None
        else bodies,
        "upstream_raws": raws,
        "commit": "response",
        "commit_calls": [],
        "graph_nodes": None,
        "folded": None,
    }


def report(tmp_path, raws, bodies=None):
    path = tmp_path / "full.jsonl.gz"
    with gzip.open(path, "wt") as fh:
        fh.write(json.dumps(row(raws, bodies)) + "\n")
    return check_full_trace(path)


def known(prompt=11, completion=5):
    return {
        "choices": [{"message": {"role": "assistant", "content": "response"}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


def captured_sse(*, usage=None, complete=True):
    wire = b'data: {"choices":[{"index":0,"delta":{"content":"response"},"finish_reason":"stop"}]}\n\n'
    if usage is not None:
        wire += (
            "data: " + json.dumps({"choices": [], "usage": usage}) + "\n\n"
        ).encode()
    if complete:
        wire += b"data: [DONE]\n\n"
    return StreamEvidence(
        {"messages": []},
        b'{"messages":[]}',
        provider_chunks=[wire],
        provider_eof=complete,
    ).raw()


def test_actual_sse_without_usage_is_unknown(tmp_path):
    result = report(tmp_path, [captured_sse()])
    assert result["status"] == "PASS"
    assert result["upstream_calls"] == result["usage_unknown_calls"] == 1
    assert result["prompt_tokens"] is result["completion_tokens"] is None
    assert result["usage_complete"] is False
    assert (
        result["known_prompt_tokens"] == result["known_completion_tokens"] == 0
    )


@pytest.mark.parametrize(
    "usage", [None, {"prompt_tokens": 12, "completion_tokens": 3}]
)
def test_partial_stream_counters_are_subtotals_not_final_usage(tmp_path, usage):
    result = report(tmp_path, [captured_sse(usage=usage, complete=False)])
    assert result["usage_unknown_calls"] == 1 and not result["usage_complete"]
    assert result["prompt_tokens"] is result["completion_tokens"] is None
    assert result["known_prompt_tokens"] == (12 if usage else 0)
    assert result["known_completion_tokens"] == (3 if usage else 0)


@pytest.mark.parametrize("stream", [False, True])
def test_actually_reported_zero_is_measured_zero(tmp_path, stream):
    raw = (
        captured_sse(usage={"prompt_tokens": 0, "completion_tokens": 0})
        if stream
        else known(0, 0)
    )
    result = report(tmp_path, [raw])
    assert (
        result["usage_complete"] is True and result["usage_unknown_calls"] == 0
    )
    assert result["prompt_tokens"] == result["completion_tokens"] == 0


def test_mixed_calls_never_present_known_subtotal_as_full_total(tmp_path):
    partial = known()
    partial["usage"].pop("completion_tokens")
    result = report(
        tmp_path, [known(8, 2), captured_sse(), partial, known(0, 0)]
    )
    assert result["upstream_calls"] == 4 and result["usage_unknown_calls"] == 2
    assert result["prompt_tokens"] is result["completion_tokens"] is None
    assert (
        result["known_prompt_tokens"] == 19
        and result["known_completion_tokens"] == 2
    )


def test_complete_nonstream_usage_preserves_integer_totals(tmp_path):
    result = report(tmp_path, [known(8, 2), known(4, 3)])
    assert result["status"] == "PASS" and result["usage_complete"]
    assert result["prompt_tokens"] == result["known_prompt_tokens"] == 12
    assert result["completion_tokens"] == result["known_completion_tokens"] == 5
    assert result["usage_unknown_calls"] == 0


def test_failed_request_without_raw_response_is_unknown_call(tmp_path):
    result = report(
        tmp_path,
        [],
        bodies=[{"messages": [{"role": "user", "content": "task"}]}],
    )
    assert result["status"] == "FAIL" and result["upstream_calls"] == 1
    assert result["usage_unknown_calls"] == 1 and not result["usage_complete"]
    assert result["prompt_tokens"] is result["completion_tokens"] is None


def test_no_observed_calls_has_zero_total_without_fabricating_a_call(tmp_path):
    result = report(tmp_path, [])
    assert result["upstream_calls"] == result["usage_unknown_calls"] == 0
    assert (
        result["usage_complete"]
        and result["prompt_tokens"] == result["completion_tokens"] == 0
    )
    assert result["status"] == "FAIL"  # still missing full upstream payloads


@pytest.mark.parametrize("value", [None, -1, False, "0", 1.5])
def test_invalid_or_missing_counter_is_not_silently_coerced_to_zero(
    tmp_path, value
):
    raw = known()
    raw["usage"]["prompt_tokens"] = value
    result = report(tmp_path, [raw])
    assert not result["usage_complete"] and result["usage_unknown_calls"] == 1
    assert result["prompt_tokens"] is result["completion_tokens"] is None
    assert (
        result["known_prompt_tokens"] == 0
        and result["known_completion_tokens"] == 5
    )
