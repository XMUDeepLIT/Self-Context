"""Shared native-tool API adaptations of SelfCompact and MEM1 prompt+rollout.

Official SelfCompact rubric/decision/summarize methods are executed unchanged
from the pinned source. MEM1 keeps only prompt + latest response + new tool
info,
as its released inference pipeline does; this is NOT its RL-trained checkpoint.
All real API calls, including probes/summaries, share the 100-call budget.
"""

import ast
import asyncio
import copy
import gzip
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import time
import types
import typing
import uuid
from typing import Any

import httpx

D = pathlib.Path(__file__).resolve().parents[1] / "selfcompact"
SC = D / "official/selfcompact"
LABELS = {
    "selfcompact": (
        "SelfCompact (official context policy; " "common-budget API adaptation)"
    ),
    "mem1": "MEM1 prompt+rollout (no RL; native-tool API adaptation)",
}


class MethodBudget(Exception):
    """The shared model-call or native-context budget has been exhausted."""


class InfrastructureFailure(Exception):
    """The model transport failed before returning a usable response."""


class ProtocolFailure(Exception):
    """Native observations do not match the previous assistant action."""


def log(path: str | pathlib.Path, row: dict[str, Any]) -> None:
    """Append a JSON event to a run-owned compressed trace."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def key(value: Any) -> str:
    """Hash a JSON request independently of dictionary insertion order."""
    serialized = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode()).hexdigest()


class Response(dict):
    """Expose JSON fields through the official policy attribute API."""

    def __getattr__(self, name: str) -> Any:
        """Read a response field using the official policy attribute API."""
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        """Return a detached JSON-compatible representation."""
        del kwargs  # Preserve the official model_dump keyword interface.
        return json.loads(json.dumps(self))


def response(value: Any) -> Any:
    """Recursively adapt response dictionaries to attribute-access objects."""
    if isinstance(value, dict):
        return Response({name: response(item) for name, item in value.items()})
    if isinstance(value, list):
        return [response(item) for item in value]
    return value


def load_file(name: str, path: pathlib.Path) -> types.ModuleType:
    """Load a pinned policy module without adding its directory to sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load policy module {name!r} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROMPTS = load_file("_pinned_selfcompact_prompts", SC / "prompts.py")
UTILS = load_file("_pinned_selfcompact_utils", SC / "utils.py")


def _load_official_policy() -> type:
    """Extract unchanged policy methods without importing web/model runtimes."""
    source_path = SC / "agent.py"
    parsed = ast.parse(source_path.read_text())
    agent_class = next(
        node
        for node in parsed.body
        if isinstance(node, ast.ClassDef) and node.name == "ReactAgent"
    )
    methods = [
        node
        for node in agent_class.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in ("run_selfcheck", "summarize", "_decide_compaction")
    ]
    policy_class = ast.ClassDef(
        name="OfficialPolicy",
        bases=[],
        keywords=[],
        body=methods,
        decorator_list=[],
    )
    functions = [
        node
        for node in parsed.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("parse_rubric", "first_principles_verdict")
    ]
    module = ast.fix_missing_locations(
        ast.Module(body=functions + [policy_class], type_ignores=[])
    )
    namespace = dict(
        globals(),
        asyncio=asyncio,
        **{
            name: getattr(PROMPTS, name)
            for name in dir(PROMPTS)
            if name.isupper()
        },
        store_token_length=UTILS.store_token_length,
    )
    # The pinned policy retains its original typing annotations.
    namespace.update(
        {
            name: getattr(typing, name)
            for name in ("Dict", "List", "Optional", "Tuple", "Union")
        }
    )
    # Execute the pinned official AST without rewriting its policy methods.
    # pylint: disable-next=exec-used
    exec(compile(module, str(source_path), "exec"), namespace)  # noqa: S102
    return namespace["OfficialPolicy"]


OfficialPolicy = _load_official_policy()
TOKENIZERS: dict[str, Any] = {}


def tokenizer(model: str) -> Any:
    """Load a local tokenizer when a policy needs token counts."""
    if model not in TOKENIZERS:
        # Keep optional model dependencies lazy for transport-only imports.
        # pylint: disable-next=import-outside-toplevel
        from transformers import AutoTokenizer

        TOKENIZERS[model] = AutoTokenizer.from_pretrained(
            os.environ["SELF_CONTEXT_QWEN_TOKENIZER_ROOT"] + model + "-FP8",
            local_files_only=True,
            trust_remote_code=True,
        )
    return TOKENIZERS[model]


MEM1_INSTRUCTION = (
    "MEM1 prompt-and-rollout protocol (no RL checkpoint). At each "
    "step, reason and update a concise cumulative internal state "
    "inside <IS>...</IS>. This is your persistent memory: retain all "
    "essential prior findings, constraints, artifact paths, unresolved "
    "problems and information needed from the newest tool results. "
    "Only the original task prompt, your latest assistant "
    "response/action, and its real tool results are retained for the "
    "next turn; all older history is discarded. Use the ORIGINAL "
    "native tools for actions and the ORIGINAL submission mechanism "
    "for finishing. Do not invent tool results. This adapts the "
    "paper's IS/query/info tags and released "
    "latest-response-plus-information rollout to native function calls."
)


class Context(OfficialPolicy):
    """Apply a native context policy under one cumulative call/window budget."""

    def __init__(
        self,
        method: str,
        model: str,
        initial_messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        out: str | pathlib.Path,
        sid: str,
        max_output: int = 32768,
        seed: int = 0,
        client: httpx.AsyncClient | None = None,
        min_tokens: int = 40000,
        min_round: int = 3,
        period: int = 2,
        native_template: dict[str, Any] | None = None,
    ) -> None:
        """Initialize history, call accounting, and native transport."""
        if method not in LABELS:
            raise ValueError(f"Unsupported context policy: {method!r}")
        self.method = method
        self.model = model
        self.out = pathlib.Path(out)
        self.sid = sid
        self.seed = seed
        self.max_output = max_output
        self.native_template = copy.deepcopy(native_template)
        self.http = client or httpx.AsyncClient(
            trust_env=False,
            timeout=1800,
            limits=httpx.Limits(
                max_connections=1024, max_keepalive_connections=128
            ),
        )
        self.owns_client = client is None
        self.tokenizer = tokenizer(model)
        self.tools = copy.deepcopy(tools)
        self.prefix = copy.deepcopy(initial_messages)
        if method == "mem1":
            if self.prefix and self.prefix[0]["role"] == "system":
                self.prefix[0]["content"] = (
                    (self.prefix[0].get("content") or "")
                    + "\n\n"
                    + MEM1_INSTRUCTION
                )
            else:
                self.prefix.insert(
                    0, {"role": "system", "content": MEM1_INSTRUCTION}
                )
        self.history = copy.deepcopy(self.prefix)
        self.calls = 0
        self.iteration = 0
        self.last_probe_iter = None
        self.summaries = 0
        self.last_assistant = None
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.policy = "selfcompact"
        self.selfcheck_min_round = min_round
        self.selfcheck_min_tokens = min_tokens
        self.selfcheck_cap = 1000
        self.selfcheck_period = period
        self.model_type = "qwen"
        self.debug = {
            "token_lengths_each_step": [],
            "selfcheck_events": [],
            "summarize_events": [],
            "memory_events": [],
        }
        self.question = "\n".join(
            str(m.get("content") or "")
            for m in initial_messages
            if m["role"] == "user"
        )

    def count_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> int:
        """Count a normalized copy without changing delivered observations."""
        prepared = UTILS.prepare_messages_for_tokenization(
            copy.deepcopy(messages), "qwen"
        )
        return len(
            self.tokenizer.apply_chat_template(
                prepared,
                tools=tools or None,
                add_generation_prompt=True,
                enable_thinking=self.max_output > 1024,
            )
        )

    async def call_server(
        self,
        msgs: list[dict[str, Any]],
        max_tries: int = 1,
        no_tool_calls: bool = False,
        tool_description: list[dict[str, Any]] | None = None,
        extra_body_override: dict[str, Any] | None = None,
        kwarg_overrides: dict[str, Any] | None = None,
    ) -> Response:
        """Charge a shared call and enforce native delivery limits."""
        # Official keyword interface; retries share no free calls.
        del max_tries
        if self.calls >= 100:
            raise MethodBudget(
                "100 total model calls exhausted, including policy "
                "probes and summaries"
            )
        tools = (
            None
            if no_tool_calls
            else (
                tool_description if tool_description is not None else self.tools
            )
        )
        UTILS.prepare_messages_for_tokenization(copy.deepcopy(msgs), "qwen")
        count = self.count_tokens(msgs, tools)
        remaining = 131072 - count
        if remaining < 16:
            raise MethodBudget("128K native context window exhausted")
        cap = min(
            self.max_output,
            int((kwarg_overrides or {}).get("max_tokens", self.max_output)),
            remaining,
        )
        # Preserve native string JSON for actual OpenAI delivery; tokenizer prep
        # above
        # only normalizes a counting COPY, never mutates persisted real
        # observations.
        body = (
            copy.deepcopy(self.native_template)
            if self.native_template is not None
            else {
                "temperature": 0.0,
                "seed": self.seed,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        for name in (
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "max_completion_tokens",
            "stream_options",
        ):
            body.pop(name, None)
        body.update(
            model=self.model,
            messages=copy.deepcopy(msgs),
            max_tokens=cap,
            stream=False,
        )
        for m in body["messages"]:
            if "reasoning" in m:
                m["reasoning_content"] = m.pop("reasoning")
        if tools:
            body.update(
                tools=copy.deepcopy(tools),
                parallel_tool_calls=(self.native_template or {}).get(
                    "parallel_tool_calls", False
                ),
            )
        extra = copy.deepcopy(extra_body_override or {})
        if self.max_output == 1024:
            extra.setdefault("chat_template_kwargs", {})[
                "enable_thinking"
            ] = False
        body.update(extra)
        self.calls += 1
        request_id = uuid.uuid4().hex
        event = {
            "time": time.time(),
            "call": self.calls,
            "request_id": request_id,
            "method": self.method,
            "sid": self.sid,
            "probe_or_summary": no_tool_calls,
        }
        log(self.out / "requests.jsonl.gz", {**event, "request": body})
        try:
            http_response = await self.http.post(
                os.environ["SELF_CONTEXT_MODEL_URL"],
                json=body,
                headers={"X-Session-ID": self.sid},
            )
            http_response.raise_for_status()
            raw = http_response.json()
        except Exception as e:
            log(
                self.out / "responses.jsonl.gz",
                {
                    **event,
                    "infra_error_type": type(e).__name__,
                    "http_status": getattr(
                        getattr(e, "response", None), "status_code", None
                    ),
                },
            )
            raise InfrastructureFailure(str(e)) from e
        log(self.out / "responses.jsonl.gz", {**event, "response": raw})
        usage = raw.get("usage") or {}
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        return response(raw)

    async def observe(self, messages: list[dict[str, Any]]) -> None:
        """Retain genuine observations according to the selected policy."""
        if not messages:
            raise ProtocolFailure(
                "A model continuation requires real native "
                "observations or user messages"
            )
        before = self.count_tokens(self.history + messages, self.tools)
        if self.method == "mem1":
            if self.last_assistant is None:
                raise ProtocolFailure(
                    "MEM1 continuation requires a previous assistant response"
                )
            # Released Mem1Pipeline clears cur_obs, then retains cur_response +
            # info.
            self.history = (
                copy.deepcopy(self.prefix)
                + [copy.deepcopy(self.last_assistant)]
                + copy.deepcopy(messages)
            )
            after = self.count_tokens(self.history, self.tools)
            event = {
                "iteration": self.iteration,
                "tokens_before": before,
                "tokens_after": after,
                "kept_latest_assistant_only": True,
                "has_IS_or_think": bool(
                    re.search(
                        r"<(?:IS|think)>",
                        str(self.last_assistant.get("content") or ""),
                    )
                ),
            }
            self.debug["memory_events"].append(event)
            log(self.out / "policy_events.jsonl.gz", event)
        else:
            self.history += copy.deepcopy(messages)
            fire, reason, self.last_probe_iter = await self._decide_compaction(
                self.iteration,
                before,
                self.summaries,
                self.last_probe_iter,
                self.debug,
                self.history,
            )
            if fire:
                new, summary, _ = await self.summarize(
                    self.history, self.question, self.prefix
                )
                if summary:
                    self.history = new
                    self.summaries += 1
                    event = {
                        "iteration": self.iteration,
                        "tokens_before": before,
                        "tokens_after": self.count_tokens(new, self.tools),
                        "summary": summary,
                        "reason": reason,
                    }
                    self.debug["summarize_events"].append(event)
                    log(self.out / "policy_events.jsonl.gz", event)
            log(
                self.out / "policy_checks.jsonl.gz",
                {
                    "iteration": self.iteration,
                    "fired": fire,
                    "reason": reason,
                    "last_probe": self.debug["selfcheck_events"][-1]
                    if self.debug["selfcheck_events"]
                    else None,
                },
            )

    async def sample(self, no_tools: bool = False) -> dict[str, Any]:
        """Apply policy checks and issue the next budgeted native actor call."""
        while True:
            raw = await self.call_server(
                self.history,
                no_tool_calls=no_tools,
                tool_description=self.tools,
            )
            message = raw.choices[0].message.model_dump()
            calls = message.get("tool_calls") or []
            invalid = []
            for c in calls:
                try:
                    if not isinstance(
                        json.loads(c["function"]["arguments"]), dict
                    ):
                        invalid.append("non-object tool arguments")
                except (ValueError, TypeError):
                    invalid.append("invalid JSON tool arguments")
            if invalid or (
                not calls and not str(message.get("content") or "").strip()
            ):
                rejection = (
                    "Native binding rejected "
                    + (", ".join(invalid) if invalid else "an empty completion")
                    + (
                        ". No native tool was executed. Retry within "
                        "the unchanged episode budget."
                    )
                )
                self.history += [
                    {
                        "role": "assistant",
                        "content": json.dumps(message, ensure_ascii=False),
                    },
                    {"role": "user", "content": rejection},
                ]
                log(
                    self.out / "rejections.jsonl.gz",
                    {"call": self.calls, "reason": rejection},
                )
                continue
            saved = {
                "role": "assistant",
                "content": message.get("content") or "",
            }
            if calls:
                saved["tool_calls"] = copy.deepcopy(calls)
            reason = message.get("reasoning_content")
            if reason:
                if self.method == "mem1":
                    saved["content"] = (
                        "<think>" + reason + "</think>\n" + saved["content"]
                    )
                else:
                    saved["reasoning"] = reason
            self.last_assistant = copy.deepcopy(saved)
            self.history.append(saved)
            self.iteration += 1
            return raw.model_dump()

    async def close(self) -> None:
        """Close the HTTP client only when this context created it."""
        if self.owns_client:
            await self.http.aclose()
