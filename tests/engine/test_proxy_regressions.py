"""Proxy regression checks for graph parsing, delivery, and sessions."""

from __future__ import annotations

import asyncio
import json

from self_context.engine.proxy import native, native_limits
from self_context.engine.proxy.adapters import parse_openai_request
from self_context.engine.proxy.delivery import delivery_problem
from self_context.engine.proxy.native_ops import _take_graph_calls
from self_context.engine.proxy.pipeline import run_turn
from self_context.engine.proxy.ptypes import UpstreamReply
from self_context.engine.proxy.record import Recorder
from self_context.engine.proxy.session import SessionStore
from self_context.engine.proxy.settings import ContextSettings
from tests.engine.helpers import run_async

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "run",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}


def body(messages, tools=None, max_tokens=None):
    b = {"model": "mock", "messages": messages, "stream": False}
    if tools:
        b["tools"] = tools
    if max_tokens:
        b["max_tokens"] = max_tokens
    return b


def call(cid, name, args):
    return {
        "id": cid,
        "type": "function",
        "function": {"name": name, "arguments": args},
    }


class ScriptUp:
    """Replies in order from a script of (text, tool_calls, finish_reason)."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    async def chat(self, messages, **kw):
        self.calls.append(messages)
        text, tcs, fin = self.script[min(len(self.calls), len(self.script)) - 1]
        tcs = json.loads(json.dumps(tcs or []))
        msg = {"role": "assistant", "content": text}
        if tcs:
            msg["tool_calls"] = tcs
        raw = {
            "id": "x",
            "object": "chat.completion",
            "model": "m",
            "choices": [{"index": 0, "finish_reason": fin, "message": msg}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }
        return UpstreamReply(
            text=text,
            raw=raw,
            tool_calls=tcs,
            request_body={},
            prompt_tokens=1,
            completion_tokens=1,
        )


async def turn(up, msgs, tools=None, max_tokens=None, store=None):
    store = store or SessionStore()
    req = parse_openai_request(body(msgs, tools, max_tokens))
    req.model, req.mode = "mock", "self_context"
    res = await run_turn(req, store, up, Recorder("/dev/null"), 0)
    return res, store, store.get(res.session_id)


TASK = [{"role": "system", "content": "S"}, {"role": "user", "content": "task"}]

# TB-2.1 protein-assembly a, turn 16 (trace tfs_98bd9b775d15461f): unclosed <graph> holding
# Qwen tool-call XML, no </graph>
PROTEIN = (
    "…Let me query RCSB GraphQL for ligands and get fpbase sequences.\n\n<graph>\n"
    "<parameter=op>\nadd\n</parameter>\n<parameter=id>\nf6\n</parameter>\n"
    "</function>\n</tool_call>"
)


@run_async
async def test_malformed_tool_markup_survives_graph_stripping(
    configure_settings,
):
    s = native.strip_graph_block(PROTEIN)
    assert (
        "<parameter=op>" in s and "</tool_call>" in s and "<graph" not in s
    ), ("A: protein shape -- call markup survives the strip", repr(s[-60:]))
    assert (
        delivery_problem("stop", s, [], None, has_tools=True) == "malformed"
    ), "A: delivery_problem on the stripped text now says malformed"
    up = ScriptUp(
        [
            (PROTEIN, [], "stop"),
            (
                "Running it.",
                [call("c1", "bash", '{"command": "ls"}')],
                "tool_calls",
            ),
        ]
    )
    res, _, _ = await turn(up, TASK, tools=[BASH_TOOL])
    m = res.raw_openai["choices"][0]["message"]
    assert (
        res.delivery == ["malformed"]
        and len(up.calls) == 2
        and m.get("tool_calls")
        and m["tool_calls"][0]["function"]["name"] == "bash"
    ), (
        "A: end to end -- re-asked as malformed, harness gets the tool call",
        f"delivery={res.delivery} calls={len(up.calls)}",
    )
    # raw-text guard: call markup inside a CLOSED block (stripped from clean) is also seen
    closed = (
        "I'll check.\n<graph>\n<parameter=command>\ncd /app && ls\n</parameter>\n"
        "</graph>"
    )
    up = ScriptUp(
        [
            (closed, [], "stop"),
            ("ok", [call("c1", "bash", '{"command": "ls"}')], "tool_calls"),
        ]
    )
    res, _, _ = await turn(up, TASK, tools=[BASH_TOOL])
    assert res.delivery == ["malformed"] and len(up.calls) == 2, (
        "A: markup hidden in a stripped block is judged on the raw reply (re-asked)",
        str(res.delivery),
    )
    # plain-text harness: unclosed block followed by the Action line
    txt = (
        '<graph>\n<node op="add" id="f1" type="finding" parents="g">fact</node>\n'
        'Thought: next.\nAction: search {"query": "a"}'
    )
    s = native.strip_graph_block(txt)
    assert s == 'Thought: next.\nAction: search {"query": "a"}', (
        "A: unclosed block + Action line -- Action kept, block removed",
        repr(s),
    )
    up = ScriptUp([(txt, [], "stop")])
    res, _, sess = await turn(up, TASK)
    assert (
        "f1" in sess.graph.order
        and 'Action: search {"query": "a"}' in res.commit.text
    ), ("A: ... and its node op is applied", repr(res.commit.text))
    trunc = '<graph>\n<node op="add" id="a" parents="g">x</node>\n<node op="add" id="b">long text cut'
    assert (
        native.strip_graph_block(trunc) == ""
    ), "A: truncated unclosed block (no marker) still stripped whole -- no leak"
    up = ScriptUp([(closed, [], "stop")])
    res, _, _ = await turn(
        up, TASK
    )  # plain-text harness (BCP): no tools offered
    assert res.delivery == [] and len(up.calls) == 1, (
        "A: no tools offered -> raw-text guard dormant end to end (no re-ask)",
        f"delivery={res.delivery} calls={len(up.calls)}",
    )


@run_async
async def test_graph_operations_in_tool_calls(configure_settings):
    name = 'node op="add" id="f1" type="finding" parents="g" source="/app/gpt2-124M.ckpt"'

    class R:
        pass

    r = R()
    r.tool_calls = [
        call("c1", name, "{}"),
        call("c2", "bash", '{"command": "ls"}'),
    ]
    r.raw = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {"tool_calls": list(r.tool_calls)},
            }
        ]
    }
    taken = _take_graph_calls(r, {"bash"})
    from self_context.engine.parse import parse_operations

    ops = [o for t in taken for o in parse_operations(t)]
    assert (
        len(taken) == 1
        and [c["function"]["name"] for c in r.tool_calls] == ["bash"]
        and ops
        and ops[0].get("op") == "add"
        and ops[0].get("id") == "f1"
    ), ('B: \'node op="add" id="f1" ...\' is taken as a graph write', str(ops))
    r.tool_calls = [call("c1", 'node op="fold" turns="8,9,10,11"', "{}")]
    r.raw = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {"tool_calls": list(r.tool_calls)},
            }
        ]
    }
    taken = _take_graph_calls(r, {"bash"})
    ops = [o for t in taken for o in parse_operations(t)]
    assert (
        ops
        and ops[0]["op"] == "fold"
        and ops[0].get("turns") == "8,9,10,11"
        and r.tool_calls == []
        and r.raw["choices"][0]["finish_reason"] == "stop"
    ), (
        "B: 'node op=\"fold\" turns=...' -> fold op; raw finish -> stop",
        str(ops),
    )
    for nm, args in (
        ("<node", '{"op": "add", "id": "x", "content": "c"}'),
        ("graph update", '{"graph": "<node op=\\"add\\" id=\\"y\\"/>"}'),
    ):
        r.tool_calls = [call("c1", nm, args)]
        r.raw = None
        taken = _take_graph_calls(r, {"bash"})
        assert len(taken) == 1 and r.tool_calls == [], f"B: name {nm!r} taken"
    for nm in ("bash", "nodejs", "graphql_query", "node_info"):
        r.tool_calls = [call("c1", nm, "{}")]
        r.raw = None
        taken = _take_graph_calls(r, {"bash"})
        assert (
            taken == [] and len(r.tool_calls) == 1
        ), f"B: unrelated tool {nm!r} untouched"
    up = ScriptUp(
        [
            (
                "Note it.",
                [
                    call("c1", name, "{}"),
                    call("c2", "bash", '{"command": "ls"}'),
                ],
                "tool_calls",
            )
        ]
    )
    res, _, sess = await turn(up, TASK, tools=[BASH_TOOL])
    m = res.raw_openai["choices"][0]["message"]
    assert [c["function"]["name"] for c in m["tool_calls"]] == [
        "bash"
    ] and "f1" in sess.graph.order, (
        "B: end to end -- harness gets only bash, node f1 is in the graph"
    )


@run_async
async def test_delivered_text_restores_original_graph_reply(configure_settings):
    prose = (
        "Thought: "
        + "enumerate " * 200
        + '\nAction: search {"query": "hidden"}'
    )
    text = (
        '<graph>\n<node op="add" id="h1" parents="g">x</node>\n</graph>\n'
        + prose
    )
    up = ScriptUp([(text, [], "stop")])
    res, _, sess = await turn(up, TASK, max_tokens=50)
    delivered = res.raw_openai["choices"][0]["message"]["content"]
    orig = sess.originals.get(delivered.strip())
    assert (
        "capped" in res.delivery and "hidden" not in delivered
    ), "P1: delivery was capped"
    assert (
        orig is not None
        and "hidden" not in orig
        and orig.startswith("<graph>")
        and orig.endswith(delivered)
    ), (
        "P1: stored original = graph block + the capped text (no hidden Action)",
        repr((orig or "")[-40:]),
    )
    plain = "Thought: " + "word " * 300 + '\nAction: search {"query": "z"}'
    up = ScriptUp([(plain, [], "stop")])
    res, _, sess = await turn(up, TASK, max_tokens=50)
    assert sess.originals == {}, (
        "P1: capped reply without a graph block stores nothing (key == value)",
        str(list(sess.originals)[:1]),
    )


@run_async
async def test_tool_calls_restore_graph_reply_without_empty_key(
    configure_settings,
):
    g1 = '<graph>\n<node op="add" id="a1" parents="g">one</node>\n</graph>'
    g2 = '<graph>\n<node op="add" id="a2" parents="g">two</node>\n</graph>'
    st = SessionStore()
    up = ScriptUp(
        [(g1, [call("c1", "bash", '{"command": "ls"}')], "tool_calls")]
    )
    res1, st, s = await turn(up, TASK, tools=[BASH_TOOL], store=st)
    m1 = res1.raw_openai["choices"][0]["message"]
    assert "" not in s.originals and any(
        k.startswith("\x00calls:") for k in s.originals
    ), "P2: graph + tool call, no text -> not stored under ''"
    h = TASK + [
        {
            "role": "assistant",
            "content": m1["content"],
            "tool_calls": m1["tool_calls"],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "r1"},
    ]
    up = ScriptUp(
        [(g2, [call("c2", "bash", '{"command": "pwd"}')], "tool_calls")]
    )
    res2, st, s = await turn(up, h, tools=[BASH_TOOL], store=st)
    m2 = res2.raw_openai["choices"][0]["message"]
    h2 = h + [
        {
            "role": "assistant",
            "content": m2["content"],
            "tool_calls": m2["tool_calls"],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "r2"},
    ]
    restored = [
        m["content"]
        for m in native.restore_originals(h2, s.originals)
        if m.get("role") == "assistant"
    ]
    assert restored == [g1, g2], (
        "P2: each empty-text turn restores its OWN graph block",
        str(restored),
    )
    assert (
        native.restore_originals(
            [{"role": "assistant", "content": None}], {"": "X"}
        )[0]["content"]
        is None
    ), "P2: a stale '' entry is ignored"
    # BCP 1247a shape: runaway graph-only reply, length, re-asked, delivered empty
    run = "<graph>\n" + "".join(
        f'<node op="remove" id="h{i}"/>\n' for i in range(45, 3000)
    )
    up = ScriptUp([(run, [], "length")])
    res, _, s = await turn(up, TASK)
    assert s.originals == {}, (
        "P2: empty delivery with no tool call -> nothing stored",
        f"{len(s.originals)} keys",
    )
    big = (
        '<graph>\n<node op="add" id="b" parents="g">'
        + "z" * 120_000
        + "</node>\n</graph>\nAction: go"
    )
    up = ScriptUp([(big, [], "stop")])
    res, _, s = await turn(up, TASK)
    assert s.originals == {} and res.commit.text.strip() == "Action: go", (
        "P2: original above ORIGINAL_MAX_CHARS is not stored",
        repr(res.commit.text[:40]),
    )
    small = '<graph>\n<node op="add" id="b" parents="g">fact</node>\n</graph>\nAction: go'
    up = ScriptUp([(small, [], "stop")])
    res, _, s = await turn(up, TASK)
    assert s.originals == {
        "Action: go": small
    }, "P2: normal reply still stored as before"


def _conv(n_turns, obs_len):
    conv = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "task"},
    ]
    for k in range(n_turns):
        conv += [
            {"role": "assistant", "content": f'Action: search {{"q": "{k}"}}'},
            {"role": "user", "content": "Observation: " + "o" * obs_len},
        ]
    return conv


@run_async
async def test_shedding_uses_last_unshed_token_density(
    configure_settings, monkeypatch
):
    from self_context.engine.graph import Graph

    g = Graph()
    g.add("g", "goal", turn=0, type="goal")
    configure_settings(ContextSettings(self_managed_context=True))
    try:
        conv = _conv(20, 4000)
        chars = native._size(conv)
        win = 100_000
        # previous (shed) request: 0.2 tok/char; the last unshed one: 1.3 tok/char
        info = {
            "window": win,
            "ctx_tokens": 20_000,
            "last_chars": 100_000,
            "reserve": 0,
        }
        _, shed0 = native.build_native(conv, g, 0, [], self_info=dict(info))
        _, shed1 = native.build_native(
            conv, g, 0, [], self_info=dict(info, floor_per_char=1.3)
        )
        assert shed0 == 0, (
            "P3: previous ratio alone underestimates -> no drop (the bug)",
            f"chars={chars}",
        )
        assert shed1 > 0, (
            "P3: with the floor from the last unshed request -> drops",
            f"shed={shed1}",
        )
        out_a, _ = native.build_native(
            conv, g, 0, [], self_info=dict(info, floor_per_char=0.0)
        )
        out_b, _ = native.build_native(conv, g, 0, [], self_info=dict(info))
        assert out_a == out_b, "P3: floor 0 / absent -> identical output"
        # pipeline: floor only when the previous request shed turns
        monkeypatch.setattr(native_limits, "_WINDOW", win)

        class SizedUp(ScriptUp):

            async def chat(self, messages, **kw):
                r = await super().chat(messages, **kw)
                r.prompt_tokens = 20_000
                return r

        for last_shed, want in ((0, 0), (1, 1)):
            st = SessionStore()
            up0 = SizedUp([('Action: search {"q": "x"}', [], "stop")])
            res, st, s = await turn(up0, TASK, store=st)
            s.last_prompt_tokens, s.last_request_chars = 20_000, 100_000
            s.full_per_char, s.last_n_shed = 1.3, last_shed
            up = SizedUp([('Action: search {"q": "new"}', [], "stop")])
            res, _, _ = await turn(up, conv, store=st)
            assert bool(res.n_dropped) == bool(want), (
                (
                    f"P3: pipeline -- previous request shed={last_shed} -> "
                    f"{'floor applied, drops' if want else 'unchanged, no drop'}"
                ),
                f"n_dropped={res.n_dropped}",
            )
        st = SessionStore()
        up = SizedUp([('Action: search {"q": "x"}', [], "stop")])
        res, st, s = await turn(up, TASK, store=st)
        assert (
            s.full_per_char
            and abs(s.full_per_char - 20_000 / s.last_request_chars) < 1e-9
        ), "P3: an unshed request records its tokens/char"
    finally:
        configure_settings()


@run_async
async def test_multiple_graph_blocks_are_applied_and_stripped(
    configure_settings,
):
    # BCP 587a turn 18 shape: a second block after the Action
    text = (
        '<graph>\n<node op="add" id="h10" parents="g">a</node>\n</graph>\n'
        'Thought: t\nAction: search {"query": "Togekiss \\"event\\" distribution pokemon"}\n'
        '<graph>\n  <node op="remove" id="h10"/>\n  <node op="add" id="h11" parents="g">b</node>\n</graph>'
    )
    s = native.strip_graph_block(text)
    assert (
        "<graph" not in s and "<node" not in s and s.startswith("Thought:")
    ), ("P4: both blocks stripped", repr(s))
    ops = native.parse_graph_ops(text)
    assert [(o["op"], o.get("id")) for o in ops] == [
        ("add", "h10"),
        ("remove", "h10"),
        ("add", "h11"),
    ], ("P4: ops from both blocks, in order", str(ops))
    up = ScriptUp([(text, [], "stop")])
    res, _, sess = await turn(up, TASK)
    assert (
        "h11" in sess.graph.order and "<graph" not in res.commit.text
    ), "P4: end to end -- h11 in graph, nothing leaked to the harness"
    assert (
        native.strip_graph_block("Action: x\n</graph>") == "Action: x\n"
    ), "P4: stray </graph> (747a) removed"


@run_async
async def test_retry_graph_operations_are_not_applied_twice(configure_settings):
    prev = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": 'Action: search {"query": "same"}'},
        {"role": "user", "content": "Observation: r"},
    ]
    gb = (
        '<graph>\n<node op="add" id="plan16" parents="g">p</node>\n'
        '<node op="add" id="h9" parents="g">h</node>\n</graph>\n'
    )
    gb2 = gb.replace("</graph>", '<node op="remove" id="h9"/>\n</graph>')
    configure_settings(
        ContextSettings(
            self_managed_context=True,
            self_context_checkpoints=True,
            block_self_context_repeats=True,
        )
    )
    try:
        up = ScriptUp(
            [
                (gb + 'Action: search {"query": "same"}', [], "stop"),
                (gb2 + 'Action: search {"query": "other"}', [], "stop"),
            ]
        )
        res, _, sess = await turn(up, prev)
    finally:
        configure_settings()
        configure_settings()
    bad = [e for e in res.op_errors if "already" in e]
    assert len(up.calls) == 2 and not bad, (
        "P5: repeat re-ask -- no 'already exists/removed' from our own re-application",
        str(res.op_errors),
    )
    assert (
        "h9" in sess.graph.nodes and sess.graph.nodes["h9"].removed
    ), "P5: the genuinely new op of the re-asked reply is applied"
    # delivery re-ask (finish=length) repeating the block
    up = ScriptUp(
        [
            (gb + "Thought: cut", [], "length"),
            (gb + 'Action: search {"query": "q"}', [], "stop"),
        ]
    )
    res, _, sess = await turn(up, TASK)
    assert res.delivery == ["length"] and not [
        e for e in res.op_errors if "already" in e
    ], (
        "P5: delivery re-ask -- same block applied once, no fake errors",
        str(res.op_errors),
    )
    up = ScriptUp(
        [(gb, [], "stop"), (gb + 'Action: search {"query": "q"}', [], "stop")]
    )
    res, _, sess = await turn(up, TASK)
    assert len(up.calls) == 2 and not [
        e for e in res.op_errors if "already" in e
    ], (
        "P5: graph-only continuation repeating the block -- no fake errors",
        str(res.op_errors),
    )
    dup = '<graph>\n<node op="add" id="d" parents="g">x</node>\n<node op="add" id="d" parents="g">x</node>\n</graph>\nAction: a'
    up = ScriptUp([(dup, [], "stop")])
    res, _, _ = await turn(up, TASK)
    assert any("already exists" in e for e in res.op_errors), (
        "P5: within ONE reply, ops are applied as written (unchanged)",
        str(res.op_errors),
    )


@run_async
async def test_in_flight_sessions_survive_ttl_and_snapshot_resets_count(
    configure_settings, tmp_path
):
    st = SessionStore(ttl_seconds=0.05)
    s, _ = st.resolve(TASK, "self_context", "m", "S", [])
    p, _ = st.resolve(TASK, "passthrough", "m", "S", [])
    st.begin(s)
    await asyncio.sleep(0.1)
    st.resolve(
        [{"role": "user", "content": "other"}], "self_context", "m", "S", []
    )
    assert (
        st.get(s.session_id) is not None
    ), "D1: in-flight self_context session survives TTL"
    assert (
        st.get(p.session_id) is None
    ), "D1: idle passthrough session evicted exactly as before"
    st.end(s)
    st.resolve(
        [{"role": "user", "content": "other2"}], "self_context", "m", "S", []
    )
    assert (
        st.get(s.session_id) is not None
    ), "D1: end() refreshes last_seen (retry right after a long request finds it)"
    await asyncio.sleep(0.1)
    st.resolve(
        [{"role": "user", "content": "other3"}], "self_context", "m", "S", []
    )
    assert st.get(s.session_id) is None, "D1: idle again past TTL -> evicted"

    class Boom:

        async def chat(self, *a, **k):
            raise RuntimeError("upstream died")

    st = SessionStore()
    req = parse_openai_request(body(TASK))
    req.model, req.mode = "mock", "self_context"
    try:
        await run_turn(req, st, Boom(), Recorder("/dev/null"), 0)
    except RuntimeError:
        pass
    sess = next(iter(st._sessions.values()))
    assert sess.in_flight == 0, "D1: in_flight back to 0 after a failed request"
    up = ScriptUp([("Action: a", [], "stop")])
    _res, st2, sess = await turn(up, TASK)
    assert sess.in_flight == 0, "D1: in_flight back to 0 after a normal request"
    sess.in_flight = 3
    path = str(tmp_path / "sessions.pkl")
    st2.snapshot(path)
    st3 = SessionStore()
    st3.restore(path)
    assert all(
        x.in_flight == 0 for x in st3._sessions.values()
    ), "D1: snapshot/restore never carries a stale in-flight count"
    sess.in_flight = 0
