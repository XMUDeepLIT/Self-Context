"""Official FoldAgent state machine bridged to a native external tool harness.

Native tools execute ONLY in the original TB/OpenClaw harness. Branch/return are
private context actions. No RL, no ACM memory, no alternate task solver.
"""

import asyncio
import collections
import copy
import gzip
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np

# Installed by the optional pinned FoldAgent runtime.
# pylint: disable-next=import-error
from omegaconf import OmegaConf
from openai.types.chat import ChatCompletion
from transformers import AutoTokenizer
from verl import DataProto

D = Path(__file__).resolve().parents[1] / "folding"
UPSTREAM = Path(os.environ["SELF_CONTEXT_FOLDAGENT_PATH"]).resolve()
sys.path.insert(0, str(UPSTREAM))
# The pinned FoldAgent runtime is selected before importing its local modules.
# pylint: disable-next=wrong-import-position,import-error
from agents import fold_agent

# pylint: disable-next=wrong-import-position,import-error
from agents.utils import CallAPI, TaskContext

INSTRUCTIONS = """Context-Folding context protocol (MODE: MAIN).
You retain the native harness tools and task requirements. For a coherent subtask
whose detailed tool observations need not remain in MAIN, call branch(description,
prompt) as a standalone tool call. A branch inherits your full context, executes
native tools in the SAME environment, and MUST finish with return(message), giving
a faithful compact report of results, artifacts, side effects and unresolved work.
Only the returned report remains in MAIN; branch tool history is not copied back.
Never nest branches or submit the overall task while in branch mode. In MAIN,
finish using the ORIGINAL harness submission mechanism. Virtual context actions
are exceptions to the requirement that each ordinary reply use a native task tool.
"""
VIRTUAL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "branch",
            "description": (
                "Create a context branch for one coherent subtask; "
                "standalone call, MAIN only."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "description": {"type": "string"},
                    "prompt": {"type": "string"},
                },
                "required": ["description", "prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "return",
            "description": (
                "BRANCH only: return a faithful compact summary to MAIN."
            ),
            "parameters": {
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"],
            },
        },
    },
]
SESSIONS = {}
TOKENIZERS = {}


class MethodBudget(Exception):
    """The cumulative actor-call or native context budget is exhausted."""


class BridgeProtocol(Exception):
    """The native harness history cannot be reconciled with actor state."""


def key(obj: Any) -> str:
    """Hash a JSON request independently of dictionary insertion order."""
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def log(path: Path, obj: dict[str, Any]) -> None:
    """Append an event to a compressed per-session trace."""
    with gzip.open(path, "at") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")


def visible(content: Any) -> str:
    """Extract text from native plain or multipart message content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            p.get("text", "[native non-text part]")
            for p in content
            if isinstance(p, dict)
        )
    return "" if content is None else str(content)


def encode_assistant(message: dict[str, Any]) -> str:
    """Render a native assistant message in FoldAgent action syntax."""
    calls = message.get("tool_calls") or []
    virtual = [
        c for c in calls if c["function"]["name"] in ("branch", "return")
    ]
    if virtual and len(calls) == 1:
        c = calls[0]
        args = json.loads(c["function"]["arguments"])
        return (
            (message.get("content") or "")
            + "\n<function="
            + c["function"]["name"]
            + ">\n"
            + "".join(
                "<parameter=" + n + ">" + str(v) + "\n</parameter>\n"
                for n, v in args.items()
            )
            + "</function>"
        )
    if virtual:
        return "<function=native_mixed_context_action></function>"
    return "<function=native_action></function>"


class Codec:
    """Translate native tools and observations for FoldAgent."""

    def __init__(self):
        """Initialize exact-message and tool-observation recovery tables."""
        self.fixed = {}
        self.observations = {}

    def fixed_message(
        self, m: dict[str, Any], assistant: bool = False
    ) -> dict[str, Any]:
        """Encode a native message and retain its exact payload."""
        text = encode_assistant(m) if assistant else visible(m.get("content"))
        text += "\n<!--native-message:" + uuid.uuid4().hex + "-->"
        encoded = {"role": m["role"], "content": text}
        self.fixed[(encoded["role"], text)] = copy.deepcopy(m)
        return encoded

    def observation(self, messages: list[dict[str, Any]]) -> str:
        """Register genuine observations under a private actor marker."""
        uid = uuid.uuid4().hex
        self.observations[uid] = copy.deepcopy(messages)
        return (
            "NATIVE_OBSERVATION:"
            + uid
            + "\n"
            + "\n".join(visible(m.get("content")) for m in messages)
        )

    def decode(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Restore exact native messages from private actor markers."""
        out = []
        for m in messages:
            content = m.get("content") or ""
            original = self.fixed.get((m["role"], content))
            if original is not None:
                out.append(copy.deepcopy(original))
                continue
            if m["role"] == "user" and content.startswith(
                "NATIVE_OBSERVATION:"
            ):
                uid = content.split("\n", 1)[0].split(":", 1)[1]
                native = self.observations[uid]
                out.extend(copy.deepcopy(native))
                original_text = (
                    "NATIVE_OBSERVATION:"
                    + uid
                    + "\n"
                    + "\n".join(visible(n.get("content")) for n in native)
                )
                suffix = content[len(original_text) :]
                if suffix.strip():
                    out.append({"role": "user", "content": suffix})
                continue
            previous = out[-1] if out else {}
            virtual = [
                c
                for c in (previous.get("tool_calls") or [])
                if c["function"]["name"] in ("branch", "return")
            ]
            if m["role"] == "user" and virtual:
                out.extend(
                    {
                        "role": "tool",
                        "tool_call_id": c["id"],
                        "content": content,
                    }
                    for c in virtual
                )
            else:
                out.append(copy.deepcopy(m))
        return out


class NativeAPI(CallAPI):
    """Deliver actor calls under a cumulative native call/window budget."""

    def __init__(self, session):
        """Bind the official completion adapter to a native session."""
        self.session = session
        self.model = session.model
        self.tokenizer = session.tokenizer
        self.config = session.config
        self.calls = 0
        self.main_uid = None
        self.last_uid = None
        self.last_native_error = None
        self.http = httpx.AsyncClient(trust_env=False, timeout=900)
        self.client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=self.create_native)
            )
        )

    async def create_completion(self, input_ids: Any, **kwargs: Any) -> Any:
        """Charge a call before invoking the official completion path."""
        if self.calls >= self.session.max_calls:
            raise MethodBudget("Native common model-call budget exhausted")
        self.last_uid = kwargs.get("uid")
        if self.main_uid is None:
            self.main_uid = self.last_uid
        self.calls += 1
        reply = await super().create_completion(input_ids, **kwargs)
        if reply is None:
            if isinstance(self.last_native_error, MethodBudget):
                raise self.last_native_error
            raise BridgeProtocol(
                "Official CallAPI could not produce a response; "
                "never fabricate a task score"
            )
        return reply

    async def create_native(self, **kwargs: Any) -> ChatCompletion:
        """Deliver a request and retain failures for the actor wrapper."""
        try:
            return await self._create_native_impl(**kwargs)
        except Exception as exc:
            self.last_native_error = exc
            raise

    async def _create_native_impl(self, **kwargs: Any) -> ChatCompletion:
        s = self.session
        body = copy.deepcopy(s.template)
        body["messages"] = s.codec.decode(kwargs["messages"])
        body["model"] = s.model
        body["stream"] = False
        body.pop("stream_options", None)
        body["tools"] = copy.deepcopy(s.native_tools) + copy.deepcopy(
            VIRTUAL_TOOLS
        )
        body.pop("tool_choice", None)
        thinking = (body.get("chat_template_kwargs") or {}).get(
            "enable_thinking", True
        )
        count_messages = copy.deepcopy(body["messages"])
        for message in count_messages:
            for call in message.get("tool_calls") or []:
                if isinstance(call["function"].get("arguments"), str):
                    call["function"]["arguments"] = json.loads(
                        call["function"]["arguments"]
                    )
        native = s.native_tokenizer.apply_chat_template(
            count_messages,
            tools=body["tools"],
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        remaining = 131072 - len(native)
        if remaining < 16:
            raise MethodBudget("Native 128K delivery window exhausted")
        maximum = min(
            int(
                body.pop("max_tokens", None)
                or body.get("max_completion_tokens")
                or 32768
            ),
            int(kwargs.get("max_completion_tokens") or 32768),
            remaining,
        )
        body["max_completion_tokens"] = maximum
        request_id = uuid.uuid4().hex
        event = {
            "time": time.time(),
            "call": self.calls,
            "request_id": request_id,
            "uid": self.last_uid,
            "phase": "main" if self.last_uid == self.main_uid else "branch",
        }
        log(s.out / "requests.jsonl.gz", {**event, "request": body})
        if s.backend:
            raw = await s.backend(body)
        else:
            response = await self.http.post(
                __import__("os").environ["SELF_CONTEXT_MODEL_URL"],
                json=body,
                headers={"X-Session-ID": s.sid},
            )
            if response.is_error:
                log(
                    s.out / "responses.jsonl.gz",
                    {
                        **event,
                        "http_status": response.status_code,
                        "error_body": response.text,
                    },
                )
                response.raise_for_status()
            raw = response.json()
        log(s.out / "responses.jsonl.gz", {**event, "upstream_response": raw})
        s.last_raw = copy.deepcopy(raw)
        raw_message = raw["choices"][0]["message"]
        # Native assistant tool structure is restored for model delivery, not
        # flattened.
        msg = {"role": "assistant", "content": raw_message.get("content") or ""}
        if raw_message.get("tool_calls"):
            msg["tool_calls"] = copy.deepcopy(raw_message["tool_calls"])
        invalid = invalid_tool_arguments(raw_message)
        if s.strict_tool_binding and invalid:
            # Keep the actual invalid request as text; never repair/truncate
            # JSON into
            # an invented executable call, nor leave invalid arguments in API
            # history.
            msg = {
                "role": "assistant",
                "content": (raw_message.get("content") or "")
                + (
                    "\n[Unexecutable native tool request; original data "
                    "follows]\n"
                )
                + json.dumps(raw_message.get("tool_calls"), ensure_ascii=False),
            }
        encoded = s.codec.fixed_message(msg, assistant=True)["content"]
        changed = copy.deepcopy(raw)
        changed["choices"][0]["message"] = {
            "role": "assistant",
            "content": encoded,
        }
        return ChatCompletion.model_validate(changed)


def invalid_tool_arguments(message: dict[str, Any]) -> list[str]:
    """Find malformed JSON arguments before native tool execution."""
    errors = []
    for call in message.get("tool_calls") or []:
        args = call.get("function", {}).get("arguments")
        try:
            decoded = json.loads(args) if isinstance(args, str) else args
            if not isinstance(decoded, dict):
                errors.append("arguments must be a JSON object")
        except (ValueError, TypeError) as exc:
            errors.append(str(exc))
    return errors


class NativeEnvironment:
    """Route external actions to the original native harness executor."""

    def __init__(self, config, tokenizer, ability):
        """Initialize native action counters and task identity."""
        del config, tokenizer, ability  # Official environment constructor API.
        self.stats = collections.defaultdict(int)
        self.instance_info = {}

    async def init_env(self, item: DataProto) -> None:
        """Bind the upstream environment to its existing native session."""
        self.session = SESSIONS[
            item.non_tensor_batch["extra_info"][0]["instance_id"]
        ]
        self.instance_info = {
            "problem_statement": "Native task; see unchanged harness context"
        }

    async def run_action(self, response: str) -> dict[str, Any]:
        """Execute context actions or hand native tools to the harness."""
        del response  # Use the exact saved native response, not its encoding.
        s = self.session
        raw = copy.deepcopy(s.last_raw)
        message = raw["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        invalid = invalid_tool_arguments(message)
        empty = not calls and not visible(message.get("content")).strip()
        tb_missing_tool = s.bench == "tb" and not calls
        if s.strict_tool_binding and (invalid or empty or tb_missing_tool):
            error = (
                (
                    "Native tool-binding rejected malformed JSON arguments: "
                    + "; ".join(invalid)
                )
                if invalid
                else (
                    (
                        "Native TB tool-binding rejected a response "
                        "without a tool call: every ordinary TB reply "
                        "must include the original bash tool; prose is "
                        "not a submitted solution."
                    )
                    if tb_missing_tool
                    else "Native completion has no visible answer or tool call"
                )
            )
            log(
                s.out / "native_response_rejections.jsonl.gz",
                {
                    "time": time.time(),
                    "error": error,
                    "native_tool_executed": False,
                    "model_calls": s.api.calls,
                    "finish_reason": raw["choices"][0].get("finish_reason"),
                    "per_response_limit_not_episode_budget": True,
                },
            )
            return {
                "observation": error
                + (
                    ". No native tool was executed. The failed model "
                    "response counts against the unchanged total "
                    "model-call budget."
                )
            }
        if any(c["function"]["name"] in ("branch", "return") for c in calls):
            return {
                "observation": (
                    "Invalid context action for this phase or mixed "
                    "with native actions. Use one standalone branch in "
                    "MAIN, one standalone return in BRANCH."
                )
            }
        branch = s.api.last_uid != s.api.main_uid
        # A mention in assistant prose is NOT the native submit action.
        terminal = (
            any(
                "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
                in c["function"].get("arguments", "")
                for c in calls
            )
            if s.bench == "tb"
            else not calls
        )
        if branch and terminal:
            return {
                "observation": (
                    "You are in BRANCH. Do not submit or finish the "
                    "whole task; use return(message)."
                )
            }
        self.stats["native_actions"] += 1
        s.last_outer_message = copy.deepcopy(message)
        await s.outgoing.put(raw)
        if terminal:
            s.terminal = True
            return {"action": "finish"}
        wait_started = time.time()
        pending = asyncio.create_task(s.incoming.get())
        try:
            observations = await asyncio.shield(pending)
        except asyncio.CancelledError:
            # The upstream 120s wrapper must not invent a tool timeout while the
            # UNMODIFIED external harness is still executing its own timed tool
            # call.
            # Swallow only that deadline cancellation, not early shutdown
            # cancellation.
            if time.time() - wait_started < 119:
                pending.cancel()
                raise
            log(
                s.out / "bridge_waits.jsonl.gz",
                {
                    "time": time.time(),
                    "event": (
                        "waiting for genuine native tool result; "
                        "native harness owns execution deadline"
                    ),
                },
            )
            observations = await pending
        return {"observation": s.codec.observation(observations)}

    async def get_reward(
        self, item: DataProto, messages: list[dict[str, Any]], context: Any
    ) -> tuple[str, int, dict[str, Any]]:
        """Return a deferred-grading placeholder rather than a task score."""
        del item, messages, context  # Official deferred-reward callback API.
        return "", 0, {"judge_deferred": True, "placeholder_not_a_score": True}


def native_chat(
    problem: str, workflow: str, item: DataProto
) -> list[dict[str, Any]]:
    """Return the native session context to FoldAgent."""
    del problem, workflow  # Official chat factory API; item identifies context.
    return SESSIONS[
        item.non_tensor_batch["extra_info"][0]["instance_id"]
    ].initial_chat


class NativeSession:
    """Own FoldAgent state and serialize native continuations."""

    strict_tool_binding = False

    def __init__(
        self,
        sid,
        body,
        bench,
        out,
        tokenizer,
        native_tokenizer,
        backend=None,
        max_calls=100,
    ):
        """Bind one native task history to its persistent actor state."""
        self.sid = sid
        self.model = body["model"]
        self.bench = bench
        self.out = out
        out.mkdir(parents=True, exist_ok=False)
        self.tokenizer = tokenizer
        self.native_tokenizer = native_tokenizer
        self.backend = backend
        self.max_calls = max_calls
        self.codec = Codec()
        self.template = copy.deepcopy(body)
        self.native_tools = body.get("tools") or []
        if any(
            tool.get("function", {}).get("name") in ("branch", "return")
            for tool in self.native_tools
        ):
            raise ValueError("Reserved native tool name collision")
        original = copy.deepcopy(body["messages"])
        if (
            original
            and original[0]["role"] == "system"
            and isinstance(original[0].get("content"), str)
        ):
            original[0]["content"] += "\n\n" + INSTRUCTIONS
        else:
            original.insert(0, {"role": "system", "content": INSTRUCTIONS})
        self.initial_chat = [self.codec.fixed_message(m) for m in original]
        reservation = (
            len(
                tokenizer.apply_chat_template(
                    self.initial_chat, add_generation_prompt=False
                )
            )
            + 16
        )
        if reservation >= 131056:
            raise MethodBudget("Initial native prompt exceeds common window")
        self.config = OmegaConf.create(
            {
                "prompt_length": reservation,
                "response_length": 131072 - reservation,
                "plugin": {
                    "workflow": "code_branch",
                    "max_turn": max_calls,
                    "val_max_turn": max_calls,
                    "max_session": 10,
                    "val_max_session": 10,
                    "session_timeout": 28800,
                    "process_reward": None,
                    "max_traj": None,
                    "must_finish": False,
                    "double_check": False,
                    "enable_summary": False,
                    "turn_max_new_tokens": 32768,
                },
            }
        )
        self.api = NativeAPI(self)
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()
        self.lock = asyncio.Lock()
        self.cache = {}
        self.terminal = False
        self.failure = None
        self.last_outer_message = None
        self.last_raw = None
        SESSIONS[sid] = self
        (out / "manifest.json").write_text(
            json.dumps(
                {
                    "sid": sid,
                    "model": self.model,
                    "benchmark": bench,
                    "method": (
                        "Context-Folding (no RL; native-harness API "
                        "adaptation)"
                    ),
                    "max_model_calls": max_calls,
                    "native_window": 131072,
                    "original_tools": [
                        t.get("function", {}).get("name")
                        for t in self.native_tools
                    ],
                    "status": "initializing",
                },
                indent=2,
            )
        )
        self.task = asyncio.create_task(self.run())

    async def run(self) -> None:
        """Run official FoldAgent and relay terminal failures."""
        fold_agent.select_env = lambda ability, config: NativeEnvironment
        fold_agent.create_chat = native_chat
        item = DataProto()
        item.non_tensor_batch = {
            "ability": np.array(["NativeHarness"], dtype=object),
            "extra_info": np.array(
                [{"instance_id": self.sid, "workflow": "code_branch"}],
                dtype=object,
            ),
            "uid": np.array([self.sid], dtype=object),
            "reward_model": np.array([{}], dtype=object),
        }
        item.meta_info = {"generation_kwargs": {}, "max_turn": self.max_calls}
        config = OmegaConf.create(
            {
                "actor_rollout_ref": {
                    "rollout": OmegaConf.to_container(self.config)
                }
            }
        )
        try:
            outputs = await fold_agent.process_item(
                item,
                TaskContext(
                    config=config,
                    global_step=0,
                    llm_client=self.api,
                    is_train=False,
                    tokenizer=self.tokenizer,
                ),
            )
            log(
                self.out / "official.jsonl.gz",
                {
                    "finished": time.time(),
                    "outputs": [o.extra_fields for o in outputs or []],
                    "placeholder_reward_not_a_score": True,
                },
            )
            if not self.terminal:
                self.failure = MethodBudget(
                    "Official FoldAgent episode ended at native method budget"
                )
                await self.outgoing.put(self.failure)
        # Relay actor failures and cancellation to the native waiter.
        # pylint: disable-next=broad-exception-caught
        except BaseException as e:  # noqa: BLE001
            self.failure = e
            log(
                self.out / "termination.jsonl.gz",
                {
                    "time": time.time(),
                    "type": type(e).__name__,
                    "error": str(e),
                    "model_calls": self.api.calls,
                    "is_method_budget": isinstance(e, MethodBudget),
                },
            )
            await self.outgoing.put(e)
        finally:
            await self.api.http.aclose()

    def delta(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        """Locate observations after the exact previously emitted assistant."""
        messages = body["messages"]
        last = self.last_outer_message or {}
        ids = {t["id"] for t in ((last or {}).get("tool_calls") or [])}
        for i in range(len(messages) - 1, -1, -1):
            m = messages[i]
            if m["role"] != "assistant":
                continue
            mids = {t["id"] for t in (m.get("tool_calls") or [])}
            if (ids and ids == mids) or (
                not ids
                and visible(m.get("content"))
                == visible((last or {}).get("content"))
            ):
                return messages[i + 1 :]
            # OpenClaw's OpenAI adapter removes underscores from tool-call IDs.
            # Accept only a bijection with identical function names AND JSON
            # arguments;
            # restore genuine IDs on observations, never guess or reconstruct
            # results.
            if self.bench == "qwenclaw" and ids and len(mids) == len(ids):
                expected = {
                    t["id"].replace("_", ""): t for t in last["tool_calls"]
                }
                received = {t["id"]: t for t in m.get("tool_calls", [])}
                if len(expected) != len(ids) or set(expected) != set(received):
                    continue

                def payload(t):
                    f = t["function"]
                    a = f["arguments"]
                    return f["name"], json.loads(a) if isinstance(a, str) else a

                if any(
                    payload(expected[k]) != payload(received[k])
                    for k in expected
                ):
                    continue
                delta = copy.deepcopy(messages[i + 1 :])
                observed = set()
                for observation in delta:
                    if observation["role"] == "tool":
                        alias = observation.get("tool_call_id")
                        if alias not in expected:
                            raise BridgeProtocol(
                                "Unrecognized OpenClaw observation ID"
                            )
                        if alias in observed:
                            raise BridgeProtocol(
                                "Duplicate OpenClaw observation ID"
                            )
                        observed.add(alias)
                        observation["tool_call_id"] = expected[alias]["id"]
                if observed != set(expected):
                    raise BridgeProtocol(
                        "Incomplete OpenClaw native tool results"
                    )
                log(
                    self.out / "id_normalization.jsonl.gz",
                    {
                        "time": time.time(),
                        "rule": (
                            "OpenClaw underscore removal; exact "
                            "function/arguments bijection"
                        ),
                        "mapping": {k: v["id"] for k, v in expected.items()},
                    },
                )
                return delta
        log(
            self.out / "history_mismatch.jsonl.gz",
            {
                "time": time.time(),
                "expected_assistant": last,
                "received_messages": messages,
            },
        )
        raise BridgeProtocol(
            "Native harness rewrote history; do not silently "
            "restart or merge sessions"
        )

    async def handle(self, body: dict[str, Any]) -> dict[str, Any]:
        """Advance the native actor once, reusing cached duplicate responses."""
        async with self.lock:
            fingerprint = key(body)
            if fingerprint in self.cache:
                return self.cache[fingerprint]
            if self.failure is not None:
                raise self.failure
            if self.task.done() and self.terminal:
                raise BridgeProtocol(
                    "Native harness requested another completion "
                    "after terminal action"
                )
            if self.last_outer_message is not None:
                delta = self.delta(body)
                if not delta:
                    raise BridgeProtocol("Missing native tool observations")
                await self.incoming.put(delta)
            reply = await self.outgoing.get()
            if isinstance(reply, BaseException):
                raise reply
            self.cache[fingerprint] = reply
            return reply


def get_tokenizers(model: str) -> tuple[Any, Any]:
    """Return the official actor tokenizer and native delivery tokenizer."""
    if "bookkeeping" not in TOKENIZERS:
        TOKENIZERS["bookkeeping"] = AutoTokenizer.from_pretrained(
            __import__("os").environ[
                "SELF_CONTEXT_FOLDING_BOOKKEEPING_TOKENIZER"
            ],
            local_files_only=True,
            trust_remote_code=True,
        )
    if model not in TOKENIZERS:
        TOKENIZERS[model] = AutoTokenizer.from_pretrained(
            __import__("os").environ["SELF_CONTEXT_QWEN_TOKENIZER_ROOT"]
            + model
            + "-FP8",
            local_files_only=True,
            trust_remote_code=True,
        )
    return TOKENIZERS["bookkeeping"], TOKENIZERS[model]
