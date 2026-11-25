"""Offline proxy checks using a mocked upstream."""

from __future__ import annotations

import json
from dataclasses import replace

from self_context.engine.proxy.adapters import (
    commit_to_tool_call,
    conversation_from,
    parse_anthropic_request,
    parse_openai_request,
)
from self_context.engine.proxy.pipeline import run_turn
from self_context.engine.proxy.ptypes import ToolSpec
from self_context.engine.proxy.record import Recorder
from self_context.engine.proxy.session import SessionStore
from self_context.engine.proxy.settings import ContextSettings, NodeGuidance
from self_context.engine.proxy.upstream import MockUpstream
from tests.engine.helpers import run_async

# ------------------------------------------------------------------ fixtures

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the corpus.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
}


def openai_body(messages, tools=None, model="mock+self_context", stream=False):
    body = {"model": model, "messages": messages, "stream": stream}
    if tools:
        body["tools"] = tools
    return body


async def drive_openai(
    store, up, rec, turns: int, tools=None, mode="self_context"
):
    """Simulate a ReAct harness: append our reply, append the result, ask again."""
    messages = [
        {"role": "system", "content": "You are a research agent."},
        {"role": "user", "content": "Who designed the 2016 WHO report cover?"},
    ]
    matches, results = [], []
    for i in range(turns):
        req = parse_openai_request(openai_body(messages, tools, f"mock+{mode}"))
        req.model, req.mode = "mock", mode
        res = await run_turn(req, store, up, rec, 120_000)
        matches.append(res.session_match)
        results.append(res)
        if res.commit.is_tool_call:
            messages = messages + [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_{i}",
                            "type": "function",
                            "function": {
                                "name": res.commit.tool_name,
                                "arguments": json.dumps(
                                    res.commit.tool_args or {},
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": f"call_{i}",
                    "content": f"RESULT {i}: " + "x" * 300,
                },
            ]
        else:
            messages = messages + [
                {"role": "assistant", "content": res.commit.text},
                {"role": "user", "content": f"RESULT {i}: " + "x" * 300},
            ]
    return matches, results


# --------------------------------------------------------------------- tests


@run_async
async def test_session_continuity(configure_settings):
    store, up, rec = SessionStore(), MockUpstream(), Recorder("/dev/null")
    matches, results = await drive_openai(store, up, rec, turns=6)
    assert matches[0] == "cold", ("first turn is a cold start", matches[0])
    assert all(m == "strong" for m in matches[1:]), (
        "every later turn is a strong match",
        str(matches),
    )
    assert len({r.session_id for r in results}) == 1, (
        "all turns share one session",
        str({r.session_id for r in results}),
    )


@run_async
async def test_graph_grows(configure_settings):
    store, rec = SessionStore(), Recorder("/dev/null")
    up = ScriptedUpstream(
        [
            f'<graph><node op="add" id="b{i}" type="belief" parents="g">mock note {i}</node></graph>Action: search {{"query": "{i}"}}'
            for i in range(1, 6)
        ]
    )
    _, results = await drive_openai(store, up, rec, turns=5)
    assert results[-1].graph_stats["n_nodes"] == 6
    seen = up.calls[-1][-1]["content"]
    assert "<graph>" in seen
    assert "mock note 1" in seen
    assert "WHO report cover" in up.calls[-1][1]["content"]


@run_async
async def test_tool_restoration(configure_settings):
    tools = [
        ToolSpec(
            name="search",
            schema={"properties": {"query": {}}, "required": ["query"]},
        )
    ]
    good, err = commit_to_tool_call('search {"query": "abc", "k": 5}', tools)
    assert good is not None and good.tool_args["k"] == 5, (
        "valid call accepted",
        err,
    )
    bad, err = commit_to_tool_call('grep {"query": "abc"}', tools)
    assert bad is None and "unknown tool" in err, ("unknown tool refused", err)
    bad, err = commit_to_tool_call('search {"k": 5}', tools)
    assert bad is None and "missing required" in err, (
        "missing required argument refused",
        err,
    )
    bad, err = commit_to_tool_call("search {not json}", tools)
    assert bad is None and "not valid JSON" in err, (
        "malformed JSON refused",
        err,
    )

    store, up, rec = SessionStore(), MockUpstream(), Recorder("/dev/null")
    _, results = await drive_openai(
        store, up, rec, turns=3, tools=[SEARCH_TOOL]
    )
    assert all(r.commit.is_tool_call for r in results), (
        "mock produced real tool calls",
        str([r.commit.text for r in results]),
    )
    assert not any(
        r.fell_back for r in results
    ), "no fallbacks on the happy path"


@run_async
async def test_passthrough_is_untouched(configure_settings):
    store, up, rec = SessionStore(), MockUpstream(), Recorder("/dev/null")
    _, results = await drive_openai(store, up, rec, turns=3, mode="passthrough")
    sent = up.calls[-1]
    assert not any(
        "CONTEXT PROTOCOL" in str(m.get("content")) for m in sent
    ), "no protocol block injected"
    assert len(sent) >= 6, ("full history forwarded", f"{len(sent)} messages")
    assert all(r.graph_stats is None for r in results), "no graph built"


@run_async
async def test_anthropic_roundtrip(configure_settings):
    store, up, rec = SessionStore(), MockUpstream(), Recorder("/dev/null")
    body = {
        "model": "mock",
        "max_tokens": 1024,
        "system": "You are a coding agent.",
        "tools": [
            {
                "name": "read_file",
                "description": "Read a file.",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ],
        "messages": [
            {"role": "user", "content": "Find where config is loaded."}
        ],
    }
    req = parse_anthropic_request(body)
    req.mode = "flat_xml"
    res = await run_turn(req, store, up, rec, 120_000)
    assert (
        "read_file" in up.calls[-1][0]["content"]
    ), "tool surface reached the model"
    assert res.commit.is_tool_call and res.commit.tool_name == "read_file", (
        "restored as a tool call",
        res.commit.text,
    )

    # second turn, Anthropic-style tool_result inside a user turn
    body2 = dict(body)
    body2["messages"] = body["messages"] + [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": res.commit.tool_name,
                    "input": res.commit.tool_args,
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": "src/cfg.py: loads from env",
                }
            ],
        },
    ]
    req2 = parse_anthropic_request(body2)
    req2.mode = "flat_xml"
    res2 = await run_turn(req2, store, up, rec, 120_000)
    assert (
        res2.session_match == "strong" and res2.session_id == res.session_id
    ), (
        "continuation matched the same session",
        f"{res2.session_match} {res2.session_id[:12]} vs {res.session_id[:12]}",
    )
    conv = conversation_from(req2)
    assert len(conv.steps) == 1 and "src/cfg.py" in conv.steps[0].observation, (
        "tool_result parsed into a step",
        str([(s.action[:30], s.observation[:30]) for s in conv.steps]),
    )


@run_async
async def test_streams(configure_settings):
    from self_context.engine.proxy.adapters import (
        build_anthropic_response,
        build_openai_response,
    )
    from self_context.engine.proxy.ptypes import Commit, ProxyRequest
    from self_context.engine.proxy.sse import (
        anthropic_stream as _anthropic_stream,
    )
    from self_context.engine.proxy.sse import openai_stream as _openai_stream

    req = ProxyRequest(
        wire="openai", model="m", system="", messages=[], tools=[], stream=True
    )
    commit = Commit(
        text='search {"query": "a"}',
        tool_name="search",
        tool_args={"query": "a"},
    )

    chunks = [
        c
        async for c in _openai_stream(build_openai_response(commit, req, 10, 5))
    ]
    assert (
        chunks[-1].strip() == "data: [DONE]"
    ), "openai stream terminates with [DONE]"
    parsed = [
        json.loads(c[6:])
        for c in chunks
        if c.startswith("data: ") and not c.startswith("data: [DONE]")
    ]
    assert any(
        d["choices"] and d["choices"][0]["delta"].get("tool_calls")
        for d in parsed
    ), "openai stream carries the tool call"
    assert any(
        d["choices"] and d["choices"][0].get("finish_reason") == "tool_calls"
        for d in parsed
    ), "openai stream reports finish_reason"

    req.wire = "anthropic"
    events = [
        e
        async for e in _anthropic_stream(
            build_anthropic_response(commit, req, 10, 5)
        )
    ]
    names = [e.split("\n")[0][7:] for e in events]
    assert (
        names[0] == "message_start"
        and names[-1] == "message_stop"
        and "content_block_start" in names
        and "content_block_stop" in names
    ), ("anthropic stream has the required event order", str(names))
    deltas = [
        json.loads(e.split("data: ", 1)[1])
        for e in events
        if "content_block_delta" in e
    ]
    assert all(
        d["delta"]["type"] == "input_json_delta" for d in deltas
    ) and json.loads("".join(d["delta"]["partial_json"] for d in deltas)) == {
        "query": "a"
    }, "anthropic tool input streamed as input_json_delta"


@run_async
async def test_budget_bites(configure_settings):
    store, up, rec = SessionStore(), MockUpstream(), Recorder("/dev/null")
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    for i in range(8):
        req = parse_openai_request(openai_body(messages))
        req.model, req.mode = "mock", "flat_xml"
        res = await run_turn(req, store, up, rec, 4000)  # tight on purpose
        messages = messages + [
            {"role": "assistant", "content": res.commit.text},
            {"role": "user", "content": f"RESULT {i} " + "y" * 1500},
        ]
    seen = up.calls[-1][1]["content"]
    assert res.n_dropped > 0, ("history was shed", f"dropped={res.n_dropped}")
    assert "<dropped>" in seen, "a stub of every shed step is shown"
    assert res.graph_stats is None, "flat_xml does not create a graph"


class ScriptedUpstream:
    """Replays a fixed list of replies, so a specific protocol behaviour can be asserted instead of hoping the mock happens to produce it."""

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    async def aclose(self):
        return None

    async def chat(self, messages, **kw):
        from self_context.engine.proxy.ptypes import UpstreamReply

        self.calls.append(messages)
        text = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        return UpstreamReply(text=text, prompt_tokens=1, completion_tokens=1)


async def _drive(
    up, replies_needed: int, budget: int = 120_000, obs: str = "RESULT"
):
    store, rec = SessionStore(), Recorder("/dev/null")
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "fix the config reload bug"},
    ]
    out = []
    for i in range(replies_needed):
        req = parse_openai_request(openai_body(messages))
        req.model, req.mode = "mock", "self_context"
        res = await run_turn(req, store, up, rec, budget)
        out.append(res)
        messages = messages + [
            {"role": "assistant", "content": res.commit.text},
            {"role": "user", "content": f"{obs} {i} " + "z" * 900},
        ]
    return out


@run_async
async def test_open_ontology(configure_settings):
    up = ScriptedUpstream(
        [
            (
                "<graph>"
                '<node op="add" id="inv1" type="invariant" parents="g" severity="high">'
                "public load_config() signature must not change</node>"
                '<node op="add" id="f1" type="finding" parents="g" file="src/cfg.py" line="41" '
                'confidence="low">file read happens after env</node>'
                "</graph>read_file"
            ),
            (
                '<graph><node op="edit" id="f1" confidence="high" status="verified"/></graph>'
                "run_tests"
            ),
            "done",
        ]
    )
    results = await _drive(up, 3)
    seen = up.calls[-1][-1]["content"]
    assert 'type="invariant"' in seen, ("invented type survives", "")
    assert (
        'file="src/cfg.py"' in seen and 'severity="high"' in seen
    ), "invented attributes survive"
    assert 'status="verified"' in seen, (
        "invented status accepted without error",
        str(results[1].op_errors),
    )
    assert (
        'confidence="high"' in seen and 'v="2"' in seen
    ), "attribute updated by edit, node not recreated"
    types = (results[-1].graph_stats or {}).get("by_type", {})
    assert "invariant" in types and "finding" in types, (
        "diagnostics count whatever types appeared",
        str(types),
    )


@run_async
async def test_link_join(configure_settings):
    up = ScriptedUpstream(
        [
            (
                "<graph>"
                '<node op="add" id="s1" type="subgoal" parents="g" status="active">trace reload</node>'
                '<node op="add" id="s2" type="subgoal" parents="g">audit env handling</node>'
                '<node op="add" id="f1" type="finding" parents="s1">merge order inverted</node>'
                "</graph>a"
            ),
            '<graph><node op="link" id="f1" parents="s2"/></graph>b',
            "c",
        ]
    )
    results = await _drive(up, 3)
    stats = results[-1].graph_stats or {}
    assert stats.get("n_multi_parent", 0) == 1, (
        "multi-parent node exists after link",
        str(stats),
    )
    assert not results[1].op_errors, (
        "link reported no errors",
        str(results[1].op_errors),
    )
    seen = up.calls[-1][-1]["content"]
    assert 'parents="s1,s2"' in seen, "both parents rendered"


def test_flat_xml_review_reexpands():
    from self_context.engine.graph import Graph
    from self_context.engine.proxy.ptypes import Conversation, Step
    from self_context.engine.proxy.rewrite import ContextRewriter

    conv = Conversation(
        system="sys",
        goal="task",
        steps=[
            Step(
                action=f"step {i}", observation=f"UNIQUEMARKER {i} " + "z" * 900
            )
            for i in range(8)
        ],
    )
    rewriter = ContextRewriter("flat_xml", budget=3000)
    before = rewriter.build(conv, Graph(), 9, [], [], set())[-1]["content"]
    assert "UNIQUEMARKER 0" not in before and "<dropped>" in before
    after = rewriter.build(conv, Graph(), 9, [], [], {1})[-1]["content"]
    assert "<reviewed>" in after and "UNIQUEMARKER 0" in after
    assert (
        '<step n="1">' in after.split("<reviewed>")[1].split("</reviewed>")[0]
    )
    assert rewriter.n_reviewed == 1


@run_async
async def test_identical_conversations_do_not_collide(configure_settings):
    store, rec = SessionStore(), Recorder("/dev/null")
    up = ScriptedUpstream(
        ['<graph></graph><commit>search {"query": "x"}</commit>']
    )

    async def ep(mode, episode=None):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "same task"},
        ]
        seen = []
        for i in range(5):
            req = parse_openai_request(openai_body(msgs))
            req.model, req.mode, req.episode_key = "mock", mode, episode
            res = await run_turn(req, store, up, rec, 120_000)
            seen.append((res.session_match, res.session_id))
            msgs = msgs + [
                {"role": "assistant", "content": res.commit.text},
                {"role": "user", "content": "same result"},
            ]
        return seen

    # flat_xml and flat_xml both return exactly the same action text here, so their
    # message prefixes are identical -- the shape that broke the first live dry run.
    a = await ep("flat_xml")
    b = await ep("flat_xml")
    assert all(m == "strong" for m, _ in a[1:]) and all(
        m == "strong" for m, _ in b[1:]
    ), (
        "same content, different arms: both stay strong after turn 1",
        f"{[m for m, _ in a]} / {[m for m, _ in b]}",
    )
    assert a[0][1] != b[0][1], "…and they are different sessions"
    r1 = await ep("flat_xml", episode="rep1")
    r2 = await ep("flat_xml", episode="rep2")
    assert (
        len({sid for _, sid in r1}) == 1
        and len({sid for _, sid in r2}) == 1
        and r1[0][1] != r2[0][1]
    ), "same arm, repeats with X-Self-Context-Episode: separate sessions"


@run_async
async def test_format_neutralization_and_restore(configure_settings):
    from self_context.engine.proxy.rewrite import neutralize_format

    e = neutralize_format(
        'Agent. Tools: search {"query": ...}. Reply in exactly this '
        "shape:\nThought: ...\nAction: search {...}"
    )
    assert "Tools: search" in e.system, (
        "same-line tool list survives the cut",
        repr(e.system),
    )
    assert "Reply in" not in e.system and "Thought:" not in e.system, (
        "directive and template removed",
        str(e.removed),
    )
    assert e.action_label == "Action", (
        "action label captured",
        repr(e.action_label),
    )
    e2 = neutralize_format("Do it.\n\nAction: items must be logged first.")
    assert not e2.removed, (
        "single 'Action:' prose line is not a template",
        str(e2.removed),
    )

    store, rec = SessionStore(), Recorder("/dev/null")
    up = ScriptedUpstream(
        ['<graph></graph><commit>search {"query": "x"}</commit>']
    )
    msgs = [
        {
            "role": "system",
            "content": "Tools: search. Reply in exactly this shape:\n"
            "Thought: ...\nAction: search {...}",
        },
        {"role": "user", "content": "task"},
    ]
    for i in range(3):
        req = parse_openai_request(openai_body(msgs))
        req.model, req.mode = "mock", "flat_xml"
        res = await run_turn(req, store, up, rec, 120_000)
        msgs += [
            {"role": "assistant", "content": res.commit.text},
            {"role": "user", "content": "Observation: r"},
        ]
    assert res.commit.text.startswith("Action: search"), (
        "reply restored into the harness's own 'Action:' line",
        repr(res.commit.text),
    )
    assert res.session_match == "strong", (
        "…and the session still continues",
        res.session_match,
    )


@run_async
async def test_passthrough_tools(configure_settings):
    store, rec = SessionStore(), Recorder("/dev/null")
    up = MockUpstream()
    msgs = [{"role": "user", "content": "task"}]
    for i in range(3):
        req = parse_openai_request(openai_body(msgs, tools=[SEARCH_TOOL]))
        req.model, req.mode = "mock", "passthrough"
        res = await run_turn(req, store, up, rec, 120_000)
        call = res.commit.all_calls[0] if res.commit.is_tool_call else None
        msgs += [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {
                            "name": call[0],
                            "arguments": json.dumps(call[1]),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": f"c{i}", "content": "r"},
        ]
    assert res.commit.is_tool_call and res.commit.all_calls[0][0] == "search", (
        "upstream returned a native call that reached the harness",
        str(res.commit.all_calls),
    )
    assert res.session_match == "strong", (
        "passthrough with tools keeps one session",
        res.session_match,
    )


@run_async
async def test_mid_conversation_system(configure_settings):
    from self_context.engine.proxy.adapters import (
        openai_messages_for_passthrough,
    )

    body = {
        "model": "m",
        "max_tokens": 64,
        "system": [{"type": "text", "text": "S0"}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "task"}]},
            {"role": "system", "content": [{"type": "text", "text": "S1"}]},
        ],
    }
    req = parse_anthropic_request(body)
    out = openai_messages_for_passthrough(req)
    roles = [m["role"] for m in out]
    assert roles.count("system") == 1 and roles[0] == "system", (
        "only one system message, and it is first",
        str(roles),
    )
    assert out[-1]["role"] == "user" and "S1" in out[-1]["content"], (
        "the later system text is kept, in place",
        str(out[-1]),
    )
    conv = conversation_from(req)
    assert "S1" in conv.goal, (
        "graph arm keeps it too (folded into the task before any step)",
        repr(conv.goal),
    )


@run_async
async def test_final_answer_and_no_leak(configure_settings):
    from self_context.engine.proxy.adapters import (
        looks_like_call,
        strip_protocol,
    )

    assert looks_like_call('Read {"file_path": "a"}'), "call shape recognised"
    assert not looks_like_call(
        "No. Lines 9-14 decide it."
    ), "prose is not a call"
    leaked = strip_protocol(
        '<graph>\n<node op="add" id="b1">x</node>\n</graph>\n'
        "<commit>No. Lines 9-14 decide it.</commit>"
    )
    assert "<" not in leaked and leaked == "No. Lines 9-14 decide it.", (
        "protocol stripped from harness-bound text",
        repr(leaked),
    )
    store, rec = SessionStore(), Recorder("/dev/null")
    up = ScriptedUpstream(
        [
            (
                '<graph><node op="add" id="f1" type="finding" parents="g">'
                "env wins</node></graph><commit>No -- lines 9-14.</commit>"
            )
        ]
    )
    req = parse_openai_request(
        openai_body([{"role": "user", "content": "q"}], tools=[SEARCH_TOOL])
    )
    req.model, req.mode = "mock", "flat_xml"
    res = await run_turn(req, store, up, rec, 120_000)
    assert (
        not res.commit.is_tool_call
        and res.commit.text == "No -- lines 9-14."
        and not res.fell_back
    ), (
        "final answer returned as text, not forced into a call",
        f"{res.commit.text!r} fell_back={res.fell_back}",
    )


@run_async
async def test_verbatim_passthrough(configure_settings):
    from self_context.engine.proxy.pipeline import passthrough_openai

    store, rec, up = SessionStore(), Recorder("/dev/null"), MockUpstream()
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    matches = []
    for i in range(3):
        body = {
            "model": "mock",
            "messages": msgs,
            "tools": [SEARCH_TOOL],
            "seed": 7,
            "top_p": 0.9,
            "logprobs": False,
            "some_extension": {"x": 1},
        }
        req = parse_openai_request(json.loads(json.dumps(body)))
        req.mode = "passthrough"
        _status, data, res = await passthrough_openai(req, store, up, rec)
        sent = res.upstream_bodies[0]
        if i == 0:
            assert sent == body, (
                "upstream body == harness body (seed, top_p, unknown fields kept)",
                str(set(body) ^ set(sent)),
            )
            assert (
                data is res.upstream_raws[0]
                and data.get("system_fingerprint") == "mock-fp"
            ), "harness response == upstream response, unchanged"
            assert (
                data["choices"][0]["message"]["tool_calls"][0]["function"][
                    "arguments"
                ]
                == '{ "query" :  "mock" }'
            ), "argument string not re-serialised"
            assert (
                data["choices"][0]["message"].get("reasoning_content")
                == "mock reasoning"
            ), "reasoning_content passed back"
        matches.append(res.session_match)
        m = data["choices"][0]["message"]
        msgs = msgs + [
            {
                "role": "assistant",
                "content": m.get("content"),
                "tool_calls": m["tool_calls"],
            },
            {
                "role": "tool",
                "tool_call_id": m["tool_calls"][0]["id"],
                "content": "r",
            },
        ]
    assert matches == ["cold", "strong", "strong"], (
        "verbatim passthrough keeps one session",
        str(matches),
    )


@run_async
async def test_generation_params_all_arms(configure_settings):
    seen = {}

    class Rec(ScriptedUpstream):

        async def chat(self, messages, **kw):
            seen.setdefault("kw", kw)
            return await super().chat(messages, **kw)

    up = Rec(['<graph></graph><commit>search {"query": "x"}</commit>'])
    body = openai_body([{"role": "user", "content": "q"}])
    body.update(
        chat_template_kwargs={"enable_thinking": False}, seed=3, top_p=0.5
    )
    req = parse_openai_request(body)
    req.model, req.mode = "mock", "flat_xml"
    await run_turn(req, SessionStore(), up, Recorder("/dev/null"), 120_000)
    extra = seen["kw"].get("extra") or {}
    assert (
        extra.get("chat_template_kwargs") == {"enable_thinking": False}
        and extra.get("seed") == 3
        and extra.get("top_p") == 0.5
    ), ("flat_xml forwards chat_template_kwargs / seed / top_p", str(extra))


@run_async
async def test_self_context_native(configure_settings):
    from self_context.engine.proxy.native import build_native
    from self_context.engine.proxy.ptypes import UpstreamReply

    class NativeUp:

        def __init__(self):
            self.calls = []

        async def chat(self, messages, **kw):
            self.calls.append(messages)
            n = len(self.calls)
            content = (
                f'<graph><node op="add" id="f{n}" type="finding" parents="g">'
                f"fact {n}</node></graph>\nThought: next."
            )
            tc = [
                {
                    "id": f"call_{n}",
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": f'{{ "query" :  "q{n}" }}',
                    },
                }
            ]
            raw = {
                "id": "x",
                "object": "chat.completion",
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": content,
                            "tool_calls": tc,
                        },
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            }
            return UpstreamReply(
                text=content, raw=raw, tool_calls=tc, request_body={}
            )

    store, rec, up = SessionStore(), Recorder("/dev/null"), NativeUp()
    msgs = [
        {"role": "system", "content": "HARNESS SYSTEM"},
        {"role": "user", "content": "task"},
    ]
    matches = []
    for i in range(4):
        req = parse_openai_request(openai_body(msgs, tools=[SEARCH_TOOL]))
        req.model, req.mode = "mock", "self_context"
        res = await run_turn(req, store, up, rec, 0)
        matches.append(res.session_match)
        m = res.raw_openai["choices"][0]["message"]
        msgs = msgs + [
            {
                "role": "assistant",
                "content": m["content"],
                "tool_calls": m["tool_calls"],
            },
            {
                "role": "tool",
                "tool_call_id": m["tool_calls"][0]["id"],
                "content": f"result {i}",
            },
        ]
    sent = up.calls[-1]
    restored = [m for m in sent if m.get("role") == "assistant"]
    assert restored and all(
        "<graph>" in (m.get("content") or "") for m in restored
    ), (
        "model sees its own past replies WITH the graph block it wrote",
        str([(m.get("content") or "")[:30] for m in restored]),
    )
    assert [m for m in sent[1:-1] if m.get("role") != "assistant"] == [
        m for m in msgs[1:-2] if m.get("role") != "assistant"
    ], "non-assistant harness turns reach upstream unchanged, in order"
    assert all(
        c[0]["content"] == up.calls[0][0]["content"] for c in up.calls
    ) and up.calls[0][0]["content"].startswith(
        "HARNESS SYSTEM"
    ), "system prompt = harness system + static protocol, identical every turn"
    assert (
        "fact 3" in sent[-1]["content"] and sent[-1]["role"] == "user"
    ), "graph appended as the last message and growing"
    assert "<graph" not in (m["content"] or "") and m["content"].startswith(
        "Thought:"
    ), ("graph block stripped from what the harness gets", repr(m["content"]))
    assert (
        m["tool_calls"][0]["function"]["arguments"] == '{ "query" :  "q4" }'
    ), "tool-call arguments returned verbatim"
    assert matches == ["cold", "strong", "strong", "strong"], (
        "one session throughout",
        str(matches),
    )
    long = msgs + [
        {
            "role": "assistant",
            "content": "x" * 5000,
            "tool_calls": [
                {
                    "id": "z",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "z", "content": "y" * 5000},
    ]
    out, shed = build_native(long, store.get(res.session_id).graph, 3000, [])
    ids_called = {
        tc["id"]
        for m in out
        if m.get("role") == "assistant"
        for tc in (m.get("tool_calls") or [])
    }
    ids_answered = {
        m.get("tool_call_id") for m in out if m.get("role") == "tool"
    }
    assert shed > 0 and ids_called == ids_answered, (
        "budget sheds whole turns: every kept tool call keeps its result",
        f"shed={shed}",
    )

    class GraphOnlyUp:  # first call: graph block only; second: the action

        def __init__(self):
            self.calls = []

        async def chat(self, messages, **kw):
            self.calls.append(messages)
            t = (
                '<graph><node op="add" id="s1" type="subgoal" parents="g">x</node></graph>'
                if len(self.calls) % 2
                else 'Thought: go.\nAction: search {"query": "a"}'
            )
            return UpstreamReply(
                text=t,
                raw={"choices": [{"message": {"content": t}}]},
                request_body={},
            )

    store2, up2 = SessionStore(), GraphOnlyUp()
    m2 = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "task2"},
    ]
    req = parse_openai_request(openai_body(m2))
    req.model, req.mode = "mock", "self_context"
    res2 = await run_turn(req, store2, up2, rec, 0)
    out2 = res2.raw_openai["choices"][0]["message"]["content"]

    class LoopUp:  # always repeats the same search unless told it is a repeat

        def __init__(self):
            self.calls = []

        async def chat(self, messages, **kw):
            self.calls.append(messages)
            told = "ran exactly this action" in str(messages[-1].get("content"))
            t = (
                '<graph></graph>\nAction: search {"query": "other"}'
                if told
                else 'Action: search {"query":  "same", "k": 10}'
            )
            return UpstreamReply(
                text=t,
                raw={"choices": [{"message": {"content": t}}]},
                request_body={},
            )

    store3, up3 = SessionStore(), LoopUp()
    m3 = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "task3"},
        {
            "role": "assistant",
            "content": 'Thought: x\nAction: search {"k": 10, "query": "same"}',
        },
        {"role": "user", "content": "Observation: r"},
    ]
    req = parse_openai_request(openai_body(m3))
    req.model, req.mode = "mock", "self_context"
    res3 = await run_turn(req, store3, up3, rec, 0)
    out3 = res3.raw_openai["choices"][0]["message"]["content"]
    assert len(up3.calls) == 2 and '"other"' in out3 and "<graph" not in out3, (
        "back-to-back repeat of the previous action is re-asked; harness gets the new action",
        repr(out3),
    )

    for flag, want in (("0", 1), ("1", 2)):
        configure_settings(
            ContextSettings(
                self_managed_context=True,
                self_context_checkpoints=(flag == "1"),
                block_self_context_repeats=(flag == "1"),
            )
        )
        st, up = SessionStore(), LoopUp()
        req = parse_openai_request(openai_body(m3))
        req.model, req.mode = "mock", "self_context"
        await run_turn(req, st, up, rec, 0)
        configure_settings()
        assert len(up.calls) == want, (
            f"self mode, self_context_checkpoint_and_repeat_guards={flag}: back-to-back repeat {'re-asked at once' if want == 2 else 'only reported'}",
            f"{len(up.calls)} upstream calls",
        )
    from self_context.engine.proxy.native import action_signature, find_repeat

    hist = [
        {"role": "assistant", "content": 'Action: bash {"cmd": "pytest"}'},
        {"role": "user", "content": "Observation: 1 failed"},
        {"role": "assistant", "content": 'Action: edit {"file": "a.py"}'},
        {"role": "user", "content": "Observation: ok"},
    ]
    assert find_repeat(
        hist, action_signature('Action: bash {"cmd": "pytest"}')
    ) == (
        1,
        False,
    ), "re-running the tests after an edit is only a reminder, never a block"
    from self_context.engine.graph import Graph
    from self_context.engine.proxy.native import split_folds

    g0 = Graph()
    g0.add("g", "goal", turn=0, type="goal")
    conv = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "task"},
    ]
    for k in (1, 2, 3):
        conv += [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"c{k}",
                        "type": "function",
                        "function": {
                            "name": "search",
                            "arguments": f'{{"q": "{k}"}}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": f"c{k}",
                "content": f"R{k} " + "x" * 2000,
            },
        ]
    rest, fold, _unfold = split_folds(
        [{"op": "fold", "turns": "1,3"}, {"op": "add", "id": "f"}]
    )
    assert (
        fold == {1, 3} and len(rest) == 1
    ), "fold ops are split from graph ops"
    out, _ = build_native(conv, g0, 0, [], None, {1, 3})
    tools = {
        m["tool_call_id"]: m["content"] for m in out if m.get("role") == "tool"
    }
    assert (
        "folded by you" in tools["c1"]
        and len(tools["c1"]) < 400
        and tools["c3"].startswith("R3 ")
        and len(tools["c3"]) > 2000
        and tools["c2"].startswith("R2 ")
        and len(tools["c2"]) > 2000
    ), (
        "folded turn's long result becomes a stub; the latest turn is never folded",
        str({k: len(v) for k, v in tools.items()}),
    )
    assert set(tools) == {
        "c1",
        "c2",
        "c3",
    }, "every tool call still has its tool message"
    assert (
        "t1 [folded]" in out[-1]["content"] and "t2:" in out[-1]["content"]
    ), "turn index under the graph marks folded turns"
    outu, _ = build_native(conv, g0, 0, [], None, set())
    assert next(m for m in outu if m.get("role") == "tool")[
        "content"
    ].startswith("R1 x"), "unfolded again = original content"
    from self_context.engine.proxy.native import CHECKPOINT_EVERY

    conv7 = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "task"},
    ]
    for k in range(CHECKPOINT_EVERY):
        conv7 += [
            {"role": "assistant", "content": f'Action: search {{"q": "{k}"}}'},
            {"role": "user", "content": f"Observation: r{k}"},
        ]
    o7, _ = build_native(conv7, g0, 0, [])
    o6, _ = build_native(conv7[:-2], g0, 0, [])
    assert (
        "Checkpoint (turn 7)" in o7[-1]["content"]
        and "Checkpoint" not in o6[-1]["content"]
    ), "checkpoint review appears every N turns, not in between"
    big = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "task"},
    ]
    for k in range(6):
        big += [
            {"role": "assistant", "content": f'Action: search {{"q": "{k}"}}'},
            {"role": "user", "content": "Observation: " + "z" * 900},
        ]
    configure_settings(ContextSettings(warn_before_shedding=True))
    ow, _ = build_native(big, g0, 6000, [])
    configure_settings()
    assert "will go next" in ow[-1]["content"] and "t1" in ow[-1]["content"], (
        "shed warning names the turns that will be dropped next, before they are",
        ow[-1]["content"][-260:],
    )

    from self_context.engine.proxy.native import WINDOW_TARGET
    from self_context.engine.proxy.native import _size as nsize

    configure_settings(ContextSettings(self_managed_context=True))
    grow = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "task"},
    ]
    for k in range(8):
        grow += [
            {"role": "assistant", "content": f'Action: search {{"q": "{k}"}}'},
            {"role": "user", "content": "Observation: " + "y" * 4000},
        ]
    prev_req, _ = build_native(
        grow[:-6], g0, 0, []
    )  # the last request: 5 turns
    per_char = 0.25
    info = {
        "window": 12000,
        "ctx_tokens": int(nsize(prev_req) * per_char),
        "last_chars": nsize(prev_req),
        "reserve": 1792,
    }
    _small, shed_small = build_native(grow[:-6], g0, 0, [], self_info=info)
    big_req, shed_big = build_native(
        grow
        + [
            {"role": "assistant", "content": "Action: get x"},
            {"role": "user", "content": "Observation: " + "w" * 16000},
        ],
        g0,
        0,
        [],
        self_info=info,
    )
    configure_settings()
    est = nsize(big_req) * per_char + 1792
    assert shed_small == 0, (
        "self mode: no shedding while the outgoing request fits",
        f"prev ~{info['ctx_tokens']} tok of 12000",
    )
    assert shed_big > 0 and est <= 12000 * (WINDOW_TARGET + 0.05), (
        "self mode: a large new observation that would overflow sheds BEFORE sending",
        f"shed {shed_big}, outgoing ~{est:.0f} tok of 12000",
    )

    from self_context.engine.proxy.native import protocol_text

    configure_settings(
        ContextSettings(
            self_managed_context=True, node_guidance=NodeGuidance.OPTIONAL_FACTS
        )
    )
    pt = protocol_text()
    o103, _ = build_native(
        conv7,
        g0,
        0,
        [],
        self_info={
            "window": 131072,
            "ctx_tokens": 5000,
            "since_graph_change": 4,
        },
    )
    configure_settings()
    assert (
        "ONLY when this turn established something" in pt
        and "Stop when you can" in pt
        and 'op="link"' not in pt
        and "unfold" in pt
        and "hypothesis" not in pt
        and "Write what the folded turns showed" not in pt
    ), (
        "optional-fact guidance protocol: no forced block, one-line facts, stop rule, no link/fold-note/hypothesis",
        pt[:200],
    )
    from self_context.engine.parse import parse_operations as P

    g_ex = Graph()
    g_ex.add("g", "goal", turn=0, type="goal")
    ex = pt[pt.index("<graph>") : pt.index("</graph>") + 8]
    assert g_ex.apply(P(ex), 1) == [], (
        "optional-fact guidance example applies cleanly to a fresh graph",
        str(g_ex.apply(P(ex), 1)),
    )
    tail = o103[-1]["content"]
    assert (
        "Turn 7." in tail
        and "4 turn(s) ago" in tail
        and "otherwise write no block" in tail
        and "Checkpoint" not in tail
    ), (
        "optional-fact guidance tail: turn number + graph-unchanged fact, optional-block closing line, no checkpoint",
        tail[-300:],
    )

    for flag in ("0", "1"):
        configure_settings(
            ContextSettings(
                self_managed_context=True,
                event_checkpoints=True,
                self_context_checkpoints=(flag == "1"),
                block_self_context_repeats=(flag == "1"),
            )
        )
        o, _ = build_native(
            conv7,
            g0,
            0,
            [],
            event_checkpoint=True,
            self_info={"window": 131072, "ctx_tokens": 5000},
        )
        configure_settings()
        assert (
            "Checkpoint" in o[-1]["content"]
            and "added nothing new" in o[-1]["content"]
        ) == (flag == "1"), (
            f"self mode, self_context_checkpoint_and_repeat_guards={flag}: stall event {'delivered' if flag == '1' else 'not delivered'}",
            o[-1]["content"][-200:],
        )

    configure_settings(
        ContextSettings(
            node_guidance=NodeGuidance.REQUIRED_FACTS, folded_result_notes=True
        )
    )
    p104 = protocol_text()
    o104, _ = build_native(conv7, g0, 0, [])
    configure_settings()
    configure_settings(ContextSettings(folded_result_notes=True))
    p102 = protocol_text()
    configure_settings()
    g4 = Graph()
    g4.add("g", "goal", turn=0, type="goal")
    ex4 = p104[p104.index("<graph>") : p104.index("</graph>") + 8]
    assert (
        'id="h1"' not in p104
        and 'op="remove"' not in ex4
        and g4.apply(P(ex4), 1) == []
        and "not a record of what you searched for" in p104
        and 'id="h1"' in p102
    ), "required-fact guidance: example has no add-then-remove, applies cleanly; node rule says facts only"
    assert (
        "Write your <graph> changes first" in o104[-1]["content"]
        and "Before your normal reply, write a <graph> block" in p104
    ), "required-fact guidance: the graph block is still requested every turn"
    assert (
        len(up2.calls) == 2
        and out2.startswith("Thought: go.")
        and "s1" in store2.get(res2.session_id).graph.nodes
    ), (
        "graph-only reply is continued, harness still gets an action",
        repr(out2),
    )


@run_async
async def test_stall_redirection_and_terminal_verification(configure_settings):
    from self_context.engine.graph import Graph
    from self_context.engine.parse import parse_operations as P
    from self_context.engine.proxy.native import (
        STALLED_ACTIONS_NOTE,
        action_name,
        build_native,
        protocol_text,
    )
    from self_context.engine.proxy.ptypes import UpstreamReply

    env = ContextSettings(
        self_managed_context=True,
        self_context_checkpoints=True,
        block_self_context_repeats=True,
        event_checkpoints=True,
        concise_nodes=True,
        retain_disproved_nodes=True,
        redirect_stalled_actions=True,
    )

    def on(extra=None):
        configure_settings(replace(env, verify_terminal_actions=bool(extra)))

    def off():
        configure_settings()

    on()
    pt = protocol_text()
    off()
    ex = pt[pt.index("<graph>") : pt.index("</graph>") + 8]
    g = Graph()
    g.add("g", "goal", turn=0, type="goal")
    assert (
        'op="remove"' not in pt
        and "remove" not in pt.split("fixed parts")[1][:60]
        and "about 200 characters" in pt
        and "Nodes are never deleted" in pt
        and "reorganize the graph" not in pt
        and g.apply(P(ex), 1) == []
    ), (
        "stalled-action guidance protocol: no remove anywhere, one-line rule, never-deleted rule, no reorganize",
        str(g.apply(P(ex), 1)),
    )
    conv = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "task"},
    ]
    for k in range(4):
        conv += [
            {"role": "assistant", "content": f'Action: search {{"q": "{k}"}}'},
            {"role": "user", "content": f"Observation: r{k}"},
        ]
    on()
    o, _ = build_native(
        conv,
        g,
        0,
        [],
        event_checkpoint=True,
        self_info={
            "window": 131072,
            "ctx_tokens": 5000,
            "long_nodes": [("f7", 420)],
        },
    )
    off()
    tail = o[-1]["content"]
    assert (
        STALLED_ACTIONS_NOTE in tail
        and "Checkpoint" not in tail
        and "Node f7 is 420 characters" in tail
    ), (
        "stalled-action guidance stall event asks for a different action, not a graph review; long node stated",
        tail[-400:],
    )
    assert (
        action_name('Thought: x\nAction: finish {"answer": "a"}') == "finish"
        and action_name(None, [{"function": {"name": "Submit"}}]) == "submit"
        and action_name("Action: search {}") == "search"
    ), "action names: text Action line and native tool call"

    class Up:
        """Turn 1 adds f1 and searches; turn 2 removes f1, writes a long node and finishes; turn 3 finishes again with another answer."""

        def __init__(self):
            self.calls = []

        async def chat(self, messages, **kw):
            self.calls.append(messages)
            last = str(messages[-1].get("content"))
            n_obs = sum(
                "Observation" in str(m.get("content")) for m in messages
            )
            if "Before this is submitted" in last:
                t = '<graph></graph>\nThought: all conditions hold.\nAction: finish {"answer": "A2"}'
            elif n_obs == 0:
                t = (
                    '<graph><node op="add" id="f1" parents="g">x</node></graph>\n'
                    'Thought: go.\nAction: search {"query": "q"}'
                )
            elif n_obs == 1:
                t = (
                    '<graph><node op="remove" id="f1"/><node op="add" id="f2" parents="g">'
                    + "y" * 300
                    + '</node></graph>\nThought: done.\nAction: finish {"answer": "A1"}'
                )
            else:
                t = '<graph></graph>\nThought: again.\nAction: finish {"answer": "A3"}'
            return UpstreamReply(
                text=t,
                raw={"choices": [{"message": {"content": t}}]},
                request_body={},
            )

    rec = Recorder("/dev/null")
    for flag, want_calls in (("0", 1), ("1", 2)):
        on(flag == "1")
        st, up = SessionStore(), Up()
        m = [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "task"},
        ]
        outs, calls = [], []
        for k in range(3):
            req = parse_openai_request(openai_body(m))
            req.model, req.mode = "mock", "self_context"
            n0 = len(up.calls)
            r = await run_turn(req, st, up, rec, 0)
            calls.append(len(up.calls) - n0)
            out = r.raw_openai["choices"][0]["message"]["content"]
            outs.append(out)
            if k == 1:
                sess = st.get(r.session_id)
                node = sess.graph.nodes.get("f1")
                dead = (
                    node is not None
                    and not node.removed
                    and node.status == "dead"
                )
                longs = list(sess.long_nodes)
            m = m + [
                {"role": "assistant", "content": out},
                {"role": "user", "content": f"Observation: r{k}"},
            ]
        off()
        assert calls[1] == want_calls, (
            f"verify_terminal={flag}: first finish {'checked once (2 calls)' if flag == '1' else 'goes straight through'}",
            str(calls),
        )
        assert calls[2] == 1, (
            f"verify_terminal={flag}: a later finish in the same episode is not checked again",
            str(calls),
        )
        if flag == "1":
            assert '"A2"' in outs[1] and "<graph" not in outs[1], (
                "verify_terminal: the harness gets the reply given after the check",
                outs[1],
            )
        assert (
            dead
        ), f"stalled_action_guidance: a remove marks the node dead instead of deleting it (verify_terminal={flag})"
        assert ("f2", 300) in longs, (
            f"stalled_action_guidance: a node over 200 chars is recorded for next turn's facts (verify_terminal={flag})",
            str(longs),
        )


@run_async
async def test_checkpoint_guidance_and_output_usage(configure_settings):
    from self_context.engine.graph import Graph
    from self_context.engine.parse import parse_operations as P
    from self_context.engine.proxy.native import (
        build_native,
        no_delete,
        protocol_text,
    )

    base = ContextSettings(
        self_managed_context=True,
        self_context_checkpoints=True,
        block_self_context_repeats=True,
        event_checkpoints=True,
    )
    conv = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "task"},
    ]
    for k in range(4):
        conv += [
            {"role": "assistant", "content": f'Action: search {{"q": "{k}"}}'},
            {"role": "user", "content": f"Observation: r{k}"},
        ]
    configure_settings(replace(base, free_checkpoint_review=True))
    gf = Graph()
    gf.add("g", "goal", turn=0, type="goal")
    of, _ = build_native(
        conv,
        gf,
        0,
        [],
        event_checkpoint=True,
        self_info={"window": 131072, "ctx_tokens": 5000},
    )
    configure_settings()
    tf = of[-1]["content"]
    assert (
        "decide for yourself how to proceed" in tf
        and "plan steps" not in tf
        and 'type="plan"' not in tf
        and "Checkpoint (turn 5)" in tf
    ), (
        "free_review: checkpoint fires with the open review, no prescribed structure",
        tf[-300:],
    )
    configure_settings(base)
    gb = Graph()
    gb.add("g", "goal", turn=0, type="goal")
    ob, _ = build_native(
        conv,
        gb,
        0,
        [],
        self_info={
            "window": 131072,
            "ctx_tokens": 5000,
            "out_budget": 3200,
            "out_used": 1500,
        },
    )
    os_, _ = build_native(
        conv,
        gb,
        0,
        [],
        self_info={
            "window": 131072,
            "ctx_tokens": 5000,
            "out_budget": 3200,
            "out_used": 3300,
        },
    )
    configure_settings()
    assert (
        "Output tokens used on this task: 1,500 of a 3,200-token budget."
        in ob[-1]["content"]
        and "Write your <graph> changes first" in ob[-1]["content"]
    ), (
        "output budget: usage stated as a fact each turn; graph block still requested",
        ob[-1]["content"][-200:],
    )
    assert (
        "3,300 of a 3,200-token budget" in os_[-1]["content"]
        and "final action" not in os_[-1]["content"]
        and "Write your <graph> changes first" in os_[-1]["content"]
    ), (
        "output budget spent: still only the fact -- no instruction to finish",
        os_[-1]["content"][-250:],
    )
    configure_settings(replace(base, report_output_usage=True))
    gx = Graph()
    gx.add("g", "goal", turn=0, type="goal")
    ox, _ = build_native(
        conv,
        gx,
        0,
        [],
        self_info={
            "window": 131072,
            "ctx_tokens": 5000,
            "out_budget": 0,
            "out_used": 2345,
        },
    )
    configure_settings()
    assert (
        "Output tokens used on this task so far: 2,345." in ox[-1]["content"]
        and "budget" not in ox[-1]["content"]
    ), (
        "output usage reporting: own output so far stated, no budget, no instruction",
        ox[-1]["content"][-200:],
    )
    for flag in (
        "SELF_CONTEXT_CONCISE_NODES",
        "SELF_CONTEXT_RETAIN_DISPROVED_NODES",
    ):
        configure_settings(
            replace(
                base,
                concise_nodes=flag == "SELF_CONTEXT_CONCISE_NODES",
                retain_disproved_nodes=flag
                == "SELF_CONTEXT_RETAIN_DISPROVED_NODES",
            )
        )
        pt = protocol_text()
        g = Graph()
        g.add("g", "goal", turn=0, type="goal")
        o, _ = build_native(
            conv,
            g,
            0,
            [],
            event_checkpoint=True,
            self_info={"window": 131072, "ctx_tokens": 5000},
        )
        mapped = no_delete([{"op": "remove", "id": "x"}])
        configure_settings()
        tail = o[-1]["content"]
        ex = pt[pt.index("<graph>") : pt.index("</graph>") + 8]
        assert (
            "Checkpoint (turn" in tail
            and "added nothing new" in tail
            and "change what you do" not in tail
        ), (
            f"{flag}: default self-context policy's checkpoint review is kept (plan steps + stall note)",
            tail[-300:],
        )
        if (
            flag == "SELF_CONTEXT_RETAIN_DISPROVED_NODES"
        ):  # Concise-node guidance leaves the original graph example unchanged.
            assert g.apply(P(ex), 1) == [], (
                f"{flag}: example applies cleanly",
                str(g.apply(P(ex), 1)),
            )
        if flag == "SELF_CONTEXT_CONCISE_NODES":
            assert (
                "about 200 characters" in pt
                and 'op="remove" id="h1"' in pt
                and "Nodes are never deleted" not in pt
                and "reorganize the graph" in pt
                and mapped[0]["op"] == "remove"
            ), "concise_nodes: terse-node rule on; removes and the reorganize invitation unchanged"
        else:
            assert (
                "Nodes are never deleted" in pt
                and 'op="remove"' not in ex
                and "about 200 characters" not in pt
                and "reorganize the graph" in pt
                and mapped[0]["op"] == "edit"
                and mapped[0]["status"] == "dead"
            ), (
                "retain_disproved_nodes: never-delete rule, remove mapped to dead; node rule unchanged",
                str(mapped),
            )
