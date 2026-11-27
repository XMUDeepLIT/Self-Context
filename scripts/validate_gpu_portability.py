#!/usr/bin/env python3
"""Probe live CUDA/HF inference through the real Self-Context gateway.

No provider fixture, canned completion, external server, or CPU fallback.
This is a portability probe, NOT an FP8 benchmark reproduction.
The independent deterministic fold test is NOT evidence of model folding.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import importlib.metadata
import inspect
import json
import os
import platform
import re
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace


def dump(path, value):
    """Write local validation evidence as UTF-8 JSON."""
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def check(report, name, condition, detail=None):
    """Record an assertion without substituting a successful model response."""
    report.setdefault("assertions", []).append(
        {"name": name, "passed": bool(condition), "detail": detail}
    )


def fold_engine_test():
    """Test engine-only fold/unfold without a provider."""
    # Load optional native dependencies only when this runtime path is used.
    # pylint: disable-next=import-outside-toplevel
    from copy import deepcopy

    # Load optional native dependencies only when this runtime path is used.
    # pylint: disable-next=import-outside-toplevel
    from self_context.engine.graph import Graph

    # Load optional native dependencies only when this runtime path is used.
    # pylint: disable-next=import-outside-toplevel
    from self_context.engine.proxy.native import build_native, parse_graph_ops

    # Load optional native dependencies only when this runtime path is used.
    # pylint: disable-next=import-outside-toplevel
    from self_context.engine.proxy.native_ops import _take_folds

    # Load optional native dependencies only when this runtime path is used.
    # pylint: disable-next=import-outside-toplevel
    from self_context.engine.proxy.settings import ContextSettings, use_settings

    state = SimpleNamespace(fold_notes={}, folded=set(), n_folds=0)
    first = "FIRST_OBSERVATION_PAYLOAD " * 100
    second = "SECOND_OBSERVATION_PAYLOAD " * 100
    messages = [
        {"role": "system", "content": "Engine test only."},
        {"role": "user", "content": "Inspect two native interactions."},
    ]
    for number, observation in ((1, first), (2, second)):
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": f"ASSISTANT_PAYLOAD_{number}",
                    "reasoning_content": f"REASONING_PAYLOAD_{number}",
                    "tool_calls": [
                        {
                            "id": f"call_{number}",
                            "type": "function",
                            "function": {
                                "name": "inspect",
                                "arguments": json.dumps(
                                    {"query": f"ARGUMENT_PAYLOAD_{number}"}
                                ),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": f"call_{number}",
                    "content": observation,
                },
            ]
        )
    original = deepcopy(messages)
    graph = Graph()
    graph.add("g", "Engine-only goal", turn=0, type="goal")

    def render():
        """Render critical history without modifying the native interactions."""
        out, _ = build_native(
            messages,
            graph,
            0,
            [],
            folded=state.folded,
            notes=state.fold_notes,
            event_checkpoint=True,
            self_info={
                "window": 32768,
                "ctx_tokens": 100,
                "since_graph_change": 4,
            },
        )
        return out

    with use_settings(ContextSettings.for_profile("self_context")):
        before = render()
        _take_folds(
            state,
            parse_graph_ops(
                '<graph><node op="fold" turns="1">first '
                "evidence retained</node></graph>"
            ),
        )
        folded = render()
        folded_text = json.dumps(folded)
        first_assistant = next(
            m for m in folded if m.get("role") == "assistant"
        )
        fold_ok = (
            state.folded == {1}
            and all(
                hidden not in folded_text
                for hidden in (
                    "ASSISTANT_PAYLOAD_1",
                    "REASONING_PAYLOAD_1",
                    "ARGUMENT_PAYLOAD_1",
                    "FIRST_OBSERVATION_PAYLOAD",
                    "call_1",
                )
            )
            and "SECOND_OBSERVATION_PAYLOAD" in folded_text
            and "first evidence retained" in folded_text
            and set(first_assistant) == {"role", "content"}
            and folded[1] == original[1]
            and folded[3:5] == original[4:6]
        )
        _take_folds(
            state,
            parse_graph_ops('<graph><node op="unfold" turns="1"/></graph>'),
        )
        restored = render()
        restore_ok = (
            not state.folded
            and messages == original
            and restored[1:-1] == original[1:]
            and restored == before
        )
    return {
        "kind": "deterministic_engine_only_not_model_behavior",
        "fold_passed": fold_ok,
        "restore_passed": restore_ok,
        "before": before,
        "folded": folded,
        "restored": restored,
    }


async def live(args, report, out):
    """Run local CUDA inference with explicitly requested optional INT8."""
    # Load optional native dependencies only when this runtime path is used.
    # pylint: disable-next=import-outside-toplevel
    import httpx

    # Load optional native dependencies only when this runtime path is used.
    # pylint: disable-next=import-outside-toplevel
    import torch

    # Load optional native dependencies only when this runtime path is used.
    # pylint: disable-next=import-outside-toplevel
    import transformers

    # Load optional native dependencies only when this runtime path is used.
    # pylint: disable-next=import-outside-toplevel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    # Load optional native dependencies only when this runtime path is used.
    # pylint: disable-next=import-outside-toplevel
    from self_context.engine.proxy.native import parse_graph_ops

    # Load optional native dependencies only when this runtime path is used.
    # pylint: disable-next=import-outside-toplevel
    from self_context.engine.proxy.settings import (
        ContextSettings,
        DeliverySettings,
        RuntimeSettings,
    )

    # Load optional native dependencies only when this runtime path is used.
    # pylint: disable-next=import-outside-toplevel
    from self_context.gateway import GatewayConfig, create_app

    report["software"] = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_build": torch.version.cuda,
        "packages": {
            p: importlib.metadata.version(p) for p in ("httpx", "fastapi")
        },
    }
    report["source"] = {
        "gateway": inspect.getfile(create_app),
        "context_settings": inspect.getfile(ContextSettings),
    }
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required: refusing CPU fallback")
    report["hardware"] = [
        {
            "index": i,
            "name": torch.cuda.get_device_name(i),
            "total_bytes": torch.cuda.get_device_properties(i).total_memory,
            "capability": torch.cuda.get_device_capability(i),
        }
        for i in range(torch.cuda.device_count())
    ]
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 support required")
    model_dir = Path(args.model_dir).resolve(strict=True)
    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    architectures = cfg.architectures or []
    is_qwen35 = (
        "Qwen3_5ForConditionalGeneration" in architectures
        or cfg.model_type == "qwen3_5"
    )
    if not is_qwen35 and cfg.model_type != "qwen3":
        raise ValueError(
            f"Expected Qwen3.5 or explicit "
            f"alternate Qwen3; got {cfg.model_type}: {architectures}"
        )
    loader = (
        transformers.AutoModelForImageTextToText
        if is_qwen35
        else AutoModelForCausalLM
    )
    report["model"] = {
        "directory": str(model_dir),
        "architectures": architectures,
        "model_type": cfg.model_type,
        "loader": loader.__name__,
        "dtype": "bfloat16",
        "max_new_tokens": args.max_new_tokens,
        "temperature": 0,
    }
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True
    )
    load_options = {"dtype": torch.bfloat16, "device_map": "auto"}
    if args.load_in_8bit:
        load_options["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_8bit=True
        )
        load_options["device_map"] = {"": "cuda:0"}
    report["model"]["weight_quantization"] = (
        "bitsandbytes-int8" if args.load_in_8bit else "checkpoint-native"
    )
    model = loader.from_pretrained(
        str(model_dir), local_files_only=True, **load_options
    ).eval()
    devices = sorted({str(p.device) for p in model.parameters()})
    report["model"]["parameter_devices"] = devices
    report["model"]["device_map"] = getattr(model, "hf_device_map", {})
    if not devices or any(not d.startswith("cuda") for d in devices):
        raise RuntimeError(
            f"All parameters must be CUDA resident; found {devices}"
        )
    template = tokenizer.get_chat_template()
    supports_no_think = "enable_thinking" in template
    report["model"]["thinking_disable_supported"] = supports_no_think
    calls = report["provider_exchanges"] = []

    class HFTransport(httpx.AsyncBaseTransport):
        """Adapt real Hugging Face generation to the gateway HTTP interface."""

        async def handle_async_request(self, request):
            """Generate on CUDA and preserve the actual exchange."""
            body = json.loads(await request.aread())
            record = {
                "index": len(calls),
                "method": request.method,
                "path": request.url.path,
                "request": body,
                "started": time.time(),
            }
            calls.append(record)
            dump(out / "provider-exchanges.json", calls)
            try:
                if (
                    request.method != "POST"
                    or request.url.path != "/v1/chat/completions"
                ):
                    raise ValueError("Unexpected provider endpoint")
                if body.get("stream") or body.get("tools") or body.get("stop"):
                    raise ValueError(
                        "This text-only probe does not implement "
                        "streams/tools/stop"
                    )
                if body.get("temperature", 0) != 0 or body.get("n", 1) != 1:
                    raise ValueError(
                        "Only greedy single-completion inference supported"
                    )
                kwargs = {"enable_thinking": False} if supports_no_think else {}
                prompt = tokenizer.apply_chat_template(
                    body["messages"],
                    tokenize=False,
                    add_generation_prompt=True,
                    **kwargs,
                )
                # Chat template already inserts special tokens.
                inputs = tokenizer(
                    prompt, return_tensors="pt", add_special_tokens=False
                ).to(model.device)
                requested = (
                    body.get("max_completion_tokens")
                    or body.get("max_tokens")
                    or args.max_new_tokens
                )
                cap = min(int(requested), args.max_new_tokens)
                if cap <= 0:
                    raise ValueError("Non-positive generation budget")
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs,
                        max_new_tokens=cap,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id
                        or tokenizer.eos_token_id,
                    )
                torch.cuda.synchronize()
                new_ids = generated[0, inputs["input_ids"].shape[1] :].tolist()
                text = tokenizer.decode(new_ids, skip_special_tokens=True)
                eos = model.generation_config.eos_token_id
                eos_ids = set(eos if isinstance(eos, list) else [eos])
                finish = (
                    "stop" if new_ids and new_ids[-1] in eos_ids else "length"
                )
                usage = {
                    "prompt_tokens": inputs["input_ids"].shape[1],
                    "completion_tokens": len(new_ids),
                    "total_tokens": inputs["input_ids"].shape[1] + len(new_ids),
                }
                payload = {
                    "id": f"live-hf-{len(calls)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": body.get("model"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": finish,
                        }
                    ],
                    "usage": usage,
                }
                record.update(
                    response=payload,
                    generated_token_ids=new_ids,
                    rendered_prompt=prompt,
                    effective_max_new_tokens=cap,
                    generation_seconds=time.perf_counter() - start,
                )
                return httpx.Response(200, json=payload, request=request)
            except Exception:
                record["error"] = traceback.format_exc()
                raise
            finally:
                dump(out / "provider-exchanges.json", calls)

    report["deterministic_engine"] = fold_engine_test()
    check(
        report,
        "engine_two_observation_fold",
        report["deterministic_engine"]["fold_passed"],
    )
    check(
        report,
        "engine_exact_observation_restore",
        report["deterministic_engine"]["restore_passed"],
    )
    runtime = RuntimeSettings(model_window=32768, upstream_retries=0)
    # Disable delivery repair: every observed completion comes directly from HF,
    # and a failed graph/answer is preserved rather than repaired or fabricated.
    delivery = DeliverySettings(
        enabled=False, retries=0, upstream_max_tokens=args.max_new_tokens
    )
    report["cases"] = {}
    for name, profile, mode in [
        ("self_context", "self_context", "self_context"),
        ("vanilla", "vanilla", "passthrough"),
    ]:
        case_dir = out / name
        case_dir.mkdir(mode=0o700)
        case_dir.chmod(0o700)
        settings = dataclasses.replace(
            ContextSettings.for_profile(profile),
            runtime=runtime,
            delivery=delivery,
        )
        gateway_config = GatewayConfig(
            provider="openai",
            base_url="http://provider.invalid/v1",
            api_key="",
            model=model_dir.name,
            default_mode=mode,
            budget=0,
            context_settings=settings,
            trace_path=str(case_dir / "turns.jsonl"),
            audit_dir=str(case_dir / "wire"),
            session_file=str(case_dir / "sessions.pkl"),
        )
        app = create_app(gateway_config, transport=HFTransport())
        # Do not seed the correct answer or an operation body in the prompt.
        task = (
            "Compute 7*8. Give only the decimal integer "
            "as your final answer, with no prose or "
            "Markdown."
        )
        if name == "self_context":
            task += (
                " Before that final answer, use the supplied "
                "Self-Context protocol to add a finding node"
                " recording your computed result, with id "
                "arithmetic_result and parent g in a <graph> "
                "block."
            )
        body = {
            "model": model_dir.name,
            "messages": [{"role": "user", "content": task}],
            "temperature": 0,
            "max_tokens": args.max_new_tokens,
            "stream": False,
        }
        first_call = len(calls)
        case = report["cases"][name] = {
            "request": body,
            "context_settings": dataclasses.asdict(settings),
        }
        try:
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://gateway.invalid",
                    timeout=None,
                ) as client,
            ):
                response = await client.post("/v1/chat/completions", json=body)
                case.update(
                    status=response.status_code,
                    headers=dict(response.headers),
                    response=response.json(),
                )
                stats = await client.get("/self-context/stats")
                case["stats"] = stats.json()
                check(
                    report,
                    f"{name}_http_200",
                    response.status_code == 200,
                    (case["response"] if response.status_code != 200 else None),
                )
                message = (
                    case["response"].get("choices", [{}])[0].get("message", {})
                )
                clean = message.get("content")
                check(
                    report,
                    f"{name}_clean_answer_exact",
                    isinstance(clean, str) and clean.strip() == "56",
                    clean,
                )
                sid = response.headers.get("x-self-context-session")
                case["session_id"] = sid
                session = app.state.store.get(sid) if sid else None
                if session is not None:
                    case["graph"] = {
                        "stats": session.graph.stats(),
                        "nodes": {
                            k: dataclasses.asdict(v)
                            for k, v in session.graph.nodes.items()
                        },
                        "n_ops_applied": session.n_ops_applied,
                        "n_op_errors": session.n_op_errors,
                        "last_errors": session.last_errors,
                        "folded": sorted(session.folded),
                    }
                if name == "self_context":
                    node = (
                        session.graph.nodes.get("arithmetic_result")
                        if session is not None
                        else None
                    )
                    actual_ops = [
                        op
                        for c in calls[first_call:]
                        if "response" in c
                        for op in parse_graph_ops(
                            c["response"]["choices"][0]["message"]["content"]
                        )
                    ]
                    case["model_generated_ops"] = actual_ops
                    check(
                        report,
                        "model_generated_add",
                        any(
                            op.get("op") == "add"
                            and op.get("id") == "arithmetic_result"
                            for op in actual_ops
                        ),
                        actual_ops,
                    )
                    check(
                        report,
                        "accepted_live_graph_node",
                        node is not None
                        and "g" in node.parents
                        and not node.removed,
                        case.get("graph"),
                    )
                    check(
                        report,
                        "live_node_records_result",
                        node is not None
                        and bool(
                            re.search(r"(?<![\w.])56(?![\w.])", node.content)
                        ),
                        node.content if node else None,
                    )
                    check(
                        report,
                        "live_session_ops_no_errors",
                        session is not None
                        and session.n_ops_applied > 0
                        and session.n_op_errors == 0,
                    )
                trace = case_dir / "turns.jsonl"
                rows = (
                    [
                        json.loads(line)
                        for line in trace.read_text(
                            encoding="utf-8"
                        ).splitlines()
                    ]
                    if trace.exists()
                    else []
                )
                case["trace_rows"] = rows
                if name == "self_context":
                    check(
                        report,
                        "live_trace_graph_ops",
                        bool(rows)
                        and rows[-1].get("n_ops", 0) > 0
                        and not rows[-1].get("op_errors"),
                        rows,
                    )
                    check(
                        report,
                        "live_stats_turn",
                        case["stats"].get("turns", 0) >= 1,
                        case["stats"],
                    )
        # Native failure boundary must preserve results and accounting
        # for any error.
        # pylint: disable-next=broad-exception-caught
        except Exception:  # noqa: BLE001 - preserve failed probe evidence
            case["error"] = traceback.format_exc()
            check(report, f"{name}_completed", False, case["error"])
        case["provider_call_indices"] = list(range(first_call, len(calls)))
        check(
            report,
            f"{name}_real_inference",
            len(calls) > first_call
            and all("generated_token_ids" in c for c in calls[first_call:]),
        )
        check(
            report,
            f"{name}_real_usage",
            all(
                c.get("response", {})
                .get("usage", {})
                .get("completion_tokens", 0)
                > 0
                for c in calls[first_call:]
            )
            and len(calls) > first_call,
        )
        dump(out / "report.json", report)
    report["cuda_peak_allocated_bytes"] = {
        str(i): torch.cuda.max_memory_allocated(i)
        for i in range(torch.cuda.device_count())
    }


def parse_args(argv=None):
    """Parse portable probe settings without importing optional GPU packages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Local checkpoint directory; no downloads",
    )
    parser.add_argument(
        "--output-dir", required=True, help="New or empty evidence directory"
    )
    parser.add_argument(
        "--load-in-8bit",
        action="store_true",
        help="Explicit INT8 portability probe, not the "
        "paper's FP8 experiment configuration",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        help="Source checkout (e.g. uploaded staging "
        "root); otherwise use installed package",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        choices=range(256, 1025),
        metavar="256..1024",
    )
    args = parser.parse_args(argv)
    out = Path(args.output_dir).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("--output-dir must be new or empty (no stale evidence)")
    if args.repo_dir:
        src = args.repo_dir.resolve() / "src"
        if not (src / "self_context" / "gateway.py").is_file():
            parser.error("--repo-dir must contain src/self_context/gateway.py")
    return args


def main(argv=None):
    """Run the probe; fail if any live or engine assertion fails."""
    args = parse_args(argv)
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)
    if args.repo_dir:
        sys.path.insert(0, str(args.repo_dir.resolve() / "src"))
    # All HF files must already be local. No credentials or network needed.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    report = {
        "started": time.time(),
        "arguments": vars(args),
        "assertions": [],
        "scope": "Live greedy CUDA model inference through "
        "real gateway; engine fold test is separate",
    }
    try:
        asyncio.run(live(args, report, out))
    # Native failure boundary must preserve results and accounting for any
    # error.
    # pylint: disable-next=broad-exception-caught
    except Exception:  # noqa: BLE001 - report optional dependency/CUDA failures
        report["fatal_error"] = traceback.format_exc()
        check(report, "live_run_completed", False, report["fatal_error"])
    report["finished"] = time.time()
    report["passed"] = bool(report["assertions"]) and all(
        a["passed"] for a in report["assertions"]
    )
    dump(out / "report.json", report)
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "report": str(out / "report.json"),
                "failures": [
                    a["name"] for a in report["assertions"] if not a["passed"]
                ],
            }
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
