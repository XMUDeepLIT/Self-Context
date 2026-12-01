"""Convert a harbor agent's logs (/logs/agent) into an OpenClaw session transcript (list of JSONL
events), the input the official QwenClawBench grader expects: grade(transcript, workspace) and the
LLM judge's _summarize_transcript() both read
    {"type": "message", "message": {"role": "user"|"assistant"|"toolResult", "content": ...}}
with assistant content items {"type": "text"|"thinking"|"toolCall", ...} and toolResult content
[{"type": "text", "text": ...}].  Shell commands become OpenClaw's own tool name "exec" with
{"command": ...}, so checks that look for exec calls see the same shape as for OpenClaw runs.

Supported: CLM (agent/trajectory.ctx.json, ATIF-CTX), Spell (agent/spell-trace/trace.edn +
spell-response.json), generic harbor ATIF (agent/trajectory.json with "steps").
Harness-internal user messages (CLM context nudges, "no tool call" reminders) are dropped: an
OpenClaw transcript contains only the real user turn.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

_CLM_ANNOT = re.compile(r"^\[(context: ~|LIVE_CTX_MAIN\.txt:).*\]$", re.M)


def _user(prompt: str) -> Dict[str, Any]:
    return {"type": "message", "message": {"role": "user", "content": prompt}}


def _assistant(text: str, thinking: str, calls: List[Dict[str, Any]], usage: Optional[dict] = None) -> Dict[str, Any]:
    content: List[Dict[str, Any]] = []
    if text:
        content.append({"type": "text", "text": text})
    if thinking:
        content.append({"type": "thinking", "thinking": thinking})
    content.extend(calls)
    m: Dict[str, Any] = {"role": "assistant", "content": content,
                         "stopReason": "toolUse" if calls else "stop"}
    if usage:
        m["usage"] = usage
    return {"type": "message", "message": m}


def _tool_call(cid: str, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    return {"type": "toolCall", "id": cid, "name": name, "arguments": args}


def _tool_result(cid: str, name: str, text: str, is_error: bool = False) -> Dict[str, Any]:
    return {"type": "message", "message": {"role": "toolResult", "toolCallId": cid, "toolName": name,
                                           "content": [{"type": "text", "text": text}], "isError": is_error}}


def _bash_args(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return {"command": raw}
    if isinstance(raw, dict):
        if "command" in raw:
            return {"command": raw["command"]}
        return raw
    return {"command": str(raw)}


# ----------------------------------------------------------------------------------------- ATIF
def _atif_steps(steps: List[dict], out: List[dict]) -> None:
    for st in steps:
        if st.get("source") != "agent":
            continue
        calls, results = [], []
        for tc in st.get("tool_calls") or []:
            cid = tc.get("tool_call_id") or tc.get("id") or f"call_{len(out)}_{len(calls)}"
            fname = tc.get("function_name") or (tc.get("function") or {}).get("name") or "bash"
            args = tc.get("arguments")
            if args is None:
                args = (tc.get("function") or {}).get("arguments")
            name = "exec" if fname in ("bash", "shell", "exec", "execute_bash", "sh") else fname
            calls.append(_tool_call(cid, name, _bash_args(args) if name == "exec" else
                                    (args if isinstance(args, dict) else {"input": args})))
        obs = (st.get("observation") or {}).get("results") or []
        by_id = {r.get("source_call_id"): r for r in obs}
        for i, c in enumerate(calls):
            r = by_id.get(c["id"]) or (obs[i] if i < len(obs) else None)
            if r is not None:
                txt = r.get("content")
                if not isinstance(txt, str):
                    txt = json.dumps(txt, ensure_ascii=False)
                results.append(_tool_result(c["id"], c["name"], _CLM_ANNOT.sub("", txt).rstrip()))
        m = st.get("metrics") or {}
        usage = {"input": m.get("prompt_tokens", 0), "output": m.get("completion_tokens", 0)} if m else None
        msg = st.get("message")
        if not isinstance(msg, str):
            msg = json.dumps(msg, ensure_ascii=False) if msg else ""
        out.append(_assistant(msg.strip(), st.get("reasoning_content") or "", calls, usage))
        out.extend(results)


def from_clm(agent_dir: Path, prompt: str) -> List[dict]:
    t = json.loads((agent_dir / "trajectory.ctx.json").read_text(encoding="utf-8"))
    out = [_user(prompt)]
    steps = [s for seg in t.get("segments", []) for s in seg.get("steps", [])]
    for sub in t.get("subtrajectories") or []:
        steps += [s for seg in sub.get("segments", []) for s in seg.get("steps", [])]
    seen, uniq = set(), []
    for s in sorted(steps, key=lambda s: s.get("step_id", 0)):
        k = (s.get("step_id"), s.get("source"))
        if k not in seen:
            seen.add(k)
            uniq.append(s)
    _atif_steps(uniq, out)
    return out


def from_atif(agent_dir: Path, prompt: str) -> List[dict]:
    t = json.loads((agent_dir / "trajectory.json").read_text(encoding="utf-8"))
    out = [_user(prompt)]
    _atif_steps(t.get("steps", []) if isinstance(t, dict) else [], out)
    return out


# ---------------------------------------------------------------------------------------- Spell
def _edn():
    import mini_edn  # same directory
    return mini_edn


def _walk(form, fn):
    fn(form)
    if isinstance(form, (list, tuple)):
        for x in form:
            _walk(x, fn)
    elif isinstance(form, dict):
        for k, v in form.items():
            _walk(k, fn)
            _walk(v, fn)


def _sym(x) -> str:
    return str(x) if x.__class__.__name__ == "Symbol" else ""


def _spell_io_calls(forms) -> List[tuple]:
    """[(binding-name or None, op, args)] for every (io/<op> ...) form, with the name it is bound to
    in (!peek name (io/..) ...) / (!call-now name (io/..)) / (def name (io/..))."""
    found: List[tuple] = []
    bound: Dict[int, str] = {}

    def visit(f):
        if isinstance(f, tuple) and f:
            head = _sym(f[0])
            if head.startswith("!") or head in ("def", "let"):
                items = list(f[1:])
                for a, b in zip(items, items[1:]):
                    if _sym(a) and isinstance(b, tuple) and b and _sym(b[0]).startswith("io/"):
                        bound[id(b)] = _sym(a)
            if head.startswith("io/"):
                found.append((bound.get(id(f)), head[3:], list(f[1:])))
    _walk(forms, visit)
    return found


def _spell_defs(prompt_forms) -> Dict[str, Any]:
    defs: Dict[str, Any] = {}

    def visit(f):
        if isinstance(f, tuple) and len(f) == 3 and _sym(f[0]) == "def" and _sym(f[1]):
            v = f[2]
            if isinstance(v, tuple) and len(v) == 2 and _sym(v[0]) == "quote":
                v = v[1]
            defs[_sym(f[1])] = v
    _walk(prompt_forms, visit)
    return defs


def _spell_result_text(v) -> tuple:
    if isinstance(v, dict):
        g = {str(k): x for k, x in v.items()}
        parts = [str(g[k]) for k in ("out", "err") if g.get(k) not in (None, "")]
        if "exit" in g and g["exit"] not in (None, 0):
            parts.append(f"(exit {g['exit']})")
        txt = "\n".join(parts) if parts else json.dumps({k: str(x)[:2000] for k, x in g.items()})
        return txt, g.get("ok") is False
    return str(v), False


def from_spell(agent_dir: Path, prompt: str) -> List[dict]:
    edn = _edn()
    tr = agent_dir / "spell-trace" / "trace.edn"
    out = [_user(prompt)]
    nodes = []
    if tr.exists():
        t = edn.loads(tr.read_text(encoding="utf-8", errors="replace"))
        nodes = sorted(t.get("nodes") or [], key=lambda n: int(str(n.get("id", 0))))
    parsed_prompts = []
    for n in nodes:  # the full program each call saw is in <file>.spl (the :prompt field may be cut)
        f = agent_dir / "spell-trace" / str(n.get("file") or "")
        src = f.read_text(encoding="utf-8", errors="replace") if n.get("file") and f.exists() else (n.get("prompt") or "nil")
        try:
            parsed_prompts.append(edn.loads(src))
        except Exception:
            parsed_prompts.append(None)
    for i, n in enumerate(nodes):
        resp = n.get("response") or ""
        try:
            forms = edn.loads("(" + resp + "\n)")
        except Exception:
            forms = None
        thinks: List[str] = []
        calls: List[tuple] = []
        if forms is not None:
            def visit(f):
                if isinstance(f, tuple) and len(f) >= 2 and _sym(f[0]) == "think" and isinstance(f[1], str):
                    thinks.append(f[1])
            _walk(forms, visit)
            calls = _spell_io_calls(forms)
        else:  # unparseable (e.g. truncated) program: fall back to regexes
            thinks = re.findall(r'\(think\s+"((?:[^"\\]|\\.)*)"', resp)
            calls = [(None, "sh", [bytes(c, "utf-8").decode("unicode_escape", "ignore")])
                     for c in re.findall(r'\(io/sh\s+"((?:[^"\\]|\\.)*)"', resp)]
        nxt = _spell_defs(parsed_prompts[i + 1]) if i + 1 < len(parsed_prompts) and parsed_prompts[i + 1] is not None else {}
        tcs, res = [], []
        for j, (name, op, args) in enumerate(calls):
            cid = f"spell_{n.get('id')}_{j}"
            if op == "sh":
                tname, targs = "exec", {"command": args[0] if args and isinstance(args[0], str) else str(args)}
            else:
                tname, targs = {"read-lines": "read", "read": "read", "write": "write", "ls": "ls",
                                "grep": "grep", "edit": "edit"}.get(op, "io_" + op), \
                               {"args": [a if isinstance(a, (str, int, float)) else str(a) for a in args]}
            tcs.append(_tool_call(cid, tname, targs))
            if name and name in nxt:
                txt, err = _spell_result_text(nxt[name])
            else:
                txt, err = "(result not kept in the agent's context)", False
            res.append(_tool_result(cid, tname, txt, err))
        out.append(_assistant("\n\n".join(thinks), "", tcs))
        out.extend(res)
    rp = agent_dir / "spell-response.json"
    if rp.exists():
        try:
            r = json.loads(rp.read_text(encoding="utf-8"))
            final = r.get("result") or ""
            if not isinstance(final, str):
                final = json.dumps(final, ensure_ascii=False)
            if final:
                out.append(_assistant(final, "", []))
        except json.JSONDecodeError:
            pass
    return out


def convert(agent_dir: Path, prompt: str) -> tuple:
    agent_dir = Path(agent_dir)
    if (agent_dir / "trajectory.ctx.json").exists():
        return "clm", from_clm(agent_dir, prompt)
    if (agent_dir / "spell-response.json").exists() or (agent_dir / "spell-trace").exists():
        return "spell", from_spell(agent_dir, prompt)
    if (agent_dir / "trajectory.json").exists():
        return "atif", from_atif(agent_dir, prompt)
    return "none", [_user(prompt)]
