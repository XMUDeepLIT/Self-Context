"""Sla turn: extracted engine implementation."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

from self_context.resources import benchmarks_root

from .adapters import (
    commit_from_upstream_calls,
    openai_messages_for_passthrough,
)
from .delivery import cap_message, guarded_chat
from .native import _units
from .ptypes import TurnResult
from .settings import current_settings
from .turn_helpers import _account_all_calls, _gen_extra
from .turn_record import _finish


def _load_sla():
    """Load the configured SLA adapter module."""
    directory = current_settings().runtime.baseline_directory
    if not directory:
        directory = str(benchmarks_root() / "baselines" / "sla")
    path = Path(directory) / "sla_adapter.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"SLA adapter not found at {path}; set "
            f"SLA_BASELINE_DIR to its directory."
        )
    spec = importlib.util.spec_from_file_location("sla_adapter", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load SLA adapter from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SLA_BY_DIRECTORY: dict[str, object] = {}


async def _sla_turn(
    req, session, match, upstream, store, recorder, t0, bodies, raws
):
    """Run a stateless SLA advisor and worker over harness history."""
    directory = current_settings().runtime.baseline_directory
    if directory not in _SLA_BY_DIRECTORY:
        _SLA_BY_DIRECTORY[directory] = _load_sla()
    adapter = _SLA_BY_DIRECTORY[directory]

    base = openai_messages_for_passthrough(req)
    head, turns = _units(base)
    first = 1 if turns and turns[0][0].get("role") == "assistant" else 0
    done = sum(1 for t in turns if t and t[0].get("role") == "assistant")
    if (
        session.sla_plan is None
        or done - session.sla_epoch_trials >= adapter.TRIALS_PER_EPOCH
    ):
        task = (
            next(
                (m.get("content") for m in head if m.get("role") == "user"), ""
            )
            or ""
        )
        adv = await upstream.chat(
            adapter.advisor_messages(
                task if isinstance(task, str) else str(task),
                turns,
                first,
                session.sla_regimes,
                (session.sla_plan or {}).get("state", ""),
            ),
            model=None,
            max_tokens=1500,
            temperature=req.temperature,
            extra=_gen_extra(req),
        )
        session.n_advisor_calls += 1
        session.sla_plan = adapter.parse_advisor(adv.text or "")
        session.sla_epoch_turn_idx, session.sla_epoch_trials = len(turns), done
    session.sla_regimes[done + 1] = session.sla_plan.get("regime", "unassigned")
    messages = adapter.worker_messages(
        head, turns, session.sla_epoch_turn_idx, session.sla_plan
    )
    reply, probs = await guarded_chat(
        upstream,
        messages,
        req,
        model=None,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        stop=req.stop or None,
        extra=_gen_extra(req),
        tools=req.oai_tools or None,
        tool_choice=req.tool_choice,
    )
    if isinstance(reply.raw, dict) and reply.raw.get("choices"):
        ch = reply.raw["choices"][0]
        if cap_message(ch.setdefault("message", {}), ch, req.max_tokens):
            probs.append("capped")
            m0 = ch["message"]
            reply.text, reply.tool_calls = (
                m0.get("content") or "",
                list(m0.get("tool_calls") or []),
            )
    raw = copy.deepcopy(reply.raw) if isinstance(reply.raw, dict) else None
    _account_all_calls(reply, raw, raws)
    result = TurnResult(
        commit=commit_from_upstream_calls(reply),
        reply=reply,
        mode=req.mode,
        session_id=session.session_id,
        session_match=match,
        n_ops=0,
        rewritten_messages=messages,
    )
    result.delivery = probs
    result.raw_openai = raw
    result.upstream_bodies, result.upstream_raws = bodies, raws
    _finish(req, store, session, recorder, result, t0)
    return result
