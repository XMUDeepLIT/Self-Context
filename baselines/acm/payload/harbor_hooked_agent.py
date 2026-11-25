"""Observation-compression hooks for the native mini-swe-agent actor.

``HookedAgent`` owns the single insertion point shared by every compression
method we compare:
the place where a tool result becomes a message. A method subclasses it and
implements
``_compress``. ``OursAgent`` is our method -- no training, no new tools, no
change to what the
agent may do; only the *observation* that enters the history is replaced by a
summary written
against the task and the call that produced it. An observation is summarised
once, when it is
produced, and the summary is what gets re-sent on every later turn.

The summariser prompt, the token gate and the cache key are copied verbatim from
acm/src/obs_compress.py, so numbers from this harness and from the
BrowseComp-Plus harness
measure the same method.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from typing import TYPE_CHECKING, Any

from minisweagent.agents.interactive import (
    InteractiveAgent,
    InteractiveAgentConfig,
)
from minisweagent.models.utils.content_string import get_content_string
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from openai import OpenAI
    from openai.types.chat import ChatCompletion


# Summariser prompt: byte-identical to acm/src/obs_compress.py. Do not reword --
# the
# comparability of the two harnesses rests on this being the same instruction.

SYS_QUERY_BODY = (
    "Write a compact summary that (a) answers whatever "
    "the tool call was trying to find out, and "
    "(b) preserves every concrete fact the agent "
    "could "
    "still need: document ids, urls, identifiers,"
    " exact literal values, names, dates, "
    "numbers, "
    "counts and error messages. Copy exact "
    "strings rather than paraphrasing them. Never"
    " invent "
    "anything that is not in the output.\n"
    "TWO HARD RULES:\n"
    "1. Keep every document id that appeared in "
    "the output, even for documents you judge "
    "irrelevant -- the agent needs them to fetch the full text.\n"
    "2. End with one line `OMITTED: ...` saying "
    "concretely what you left out (for example "
    "`OMITTED: bodies of docs 4412, 9981; 38 of "
    "44 table rows`). Never let the agent believe"
    " it "
    "has seen everything. If you left nothing out, write `OMITTED: nothing`.\n"
    "Be terse: drop prose, keep facts. Reply with the summary only."
)

FOCUS_HINT = (
    "WHAT THE AGENT IS LOOKING FOR RIGHT NOW: {focus}\n"
    "Weight the summary towards this. It is the "
    "agent's current sub-goal, not its whole task"
    " -- "
    "it says what the agent needs from THIS observation."
)


def _sys(has_focus: bool) -> str:
    given = (
        ["the task"]
        + (["what the agent is looking for right now"] if has_focus else [])
        + ["one tool call", "its raw output"]
    )
    return (
        "You compress tool output for an autonomous "
        "research agent working on a task. "
        "You are given "
        + ", ".join(given[:-1])
        + " and "
        + given[-1]
        + ". "
        + SYS_QUERY_BODY
    )


def ntok(text: str) -> int:
    """Estimate tokens only for the native observation-size gate."""
    return max(
        1, len(text) // 4
    )  # the gate only; cheap and consistent across harnesses


def _scrub_api_keys(node: Any) -> None:
    """Remove every ``api_key`` anywhere under a serialised config, in place."""
    if isinstance(node, dict):
        node.pop("api_key", None)
        for value in node.values():
            _scrub_api_keys(value)
    elif isinstance(node, list):
        for value in node:
            _scrub_api_keys(value)


def _reasoning_tokens(usage: Any) -> int:
    """Thinking tokens, when the endpoint reports them separately.

    The summariser runs with thinking disabled, so this should stay 0; recording
    it anyway is
    what makes that claim checkable instead of assumed, and keeps `max_tokens`
    accounted against
    summary text only.
    """
    details = getattr(usage, "completion_tokens_details", None)
    if details is None:
        return 0
    value = getattr(details, "reasoning_tokens", None)
    if value is None and isinstance(details, dict):
        value = details.get("reasoning_tokens")
    return int(value or 0)


# Configuration


class ObsCompressConfig(BaseModel):
    """Configure observation gates, summary transport, and caching."""

    enabled: bool = False
    """Off by default; importing must not change unrequested runs."""
    model: str = ""
    """Summariser model ID; empty uses the agent's own served model."""
    api_base: str = ""
    (
        "Empty means OPENAI_API_BASE / OPENAI_BAS"
        "E_URL, which Harbor already forwards int"
        "o the\n    container. May list several in"
        "terchangeable endpoints, comma separated"
        "."
    )
    api_key: str = ""
    """Empty means OPENAI_API_KEY. Never written to the trajectory."""
    min_tokens: int = 512
    (
        "Observations at or below this stay verba"
        "tim. Held equal to `max_tokens`: an obse"
        "rvation\n    already no larger than the s"
        "ummariser's own output budget has nothin"
        "g to gain."
    )
    max_tokens: int = 512
    """Summary-only output budget; thinking is disabled."""
    focus_mode: str = "implicit"  # none | implicit
    cache_dir: str = ""
    """Off by default: fresh trial containers cannot share a cache."""
    timeout: float = 600.0
    connect_timeout: float = 15.0
    (
        "A slow read is normal on a long observat"
        "ion; a slow TCP connect is not. One flat"
        " timeout\n    would make a black-holed en"
        "dpoint cost 600s x 3 retries before fail"
        "over could start."
    )


class HookedAgentConfig(InteractiveAgentConfig):
    """Add observation compression to the native actor settings."""

    obs_compress: ObsCompressConfig = Field(default_factory=ObsCompressConfig)


# Our method: one LLM summary per observation, at the moment it enters the
# history


class ObsCompressor:
    """Summarize observations using native cache and failover rules."""

    def __init__(
        self, config: ObsCompressConfig, default_model: str = ""
    ) -> None:
        """Capture policy settings and initialize transport accounting."""
        self.enabled = config.enabled
        self.model = config.model or (
            default_model.split("/", 1)[-1] if default_model else ""
        )
        self.api_base = (
            config.api_base
            or os.environ.get("OPENAI_API_BASE")
            or os.environ.get("OPENAI_BASE_URL")
            or ""
        )
        self.api_key = (
            config.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
        )
        self.min_tokens = config.min_tokens
        self.max_tokens = config.max_tokens
        self.focus_mode = config.focus_mode
        self.cache_dir = config.cache_dir
        self.timeout, self.connect_timeout = (
            config.timeout,
            config.connect_timeout,
        )
        self._client: OpenAI | None = None
        self._bases: list[str] = []
        self._active_endpoint = 0
        self._lock = threading.Lock()
        # `sum_in`/`sum_out` charge each distinct observation once, which is
        # what a deployed
        # harness pays. These are the only source for the A column (agent +
        # summariser) of the
        # token table; nothing downstream can reconstruct them.
        self.stats = {
            "n_obs": 0,
            "n_sum": 0,
            "obs_raw": 0,
            "obs_shown": 0,
            "sum_in": 0,
            "sum_out": 0,
            "sum_reasoning": 0,
            "failures": 0,
        }
        if self.enabled and self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)

    # -- transport

    def client(self) -> OpenAI:
        """Create the summary client for the first configured endpoint."""
        if self._client is None:
            with self._lock:
                if self._client is None:
                    self._bases = [
                        base.strip()
                        for base in self.api_base.split(",")
                        if base.strip()
                    ]
                    self._active_endpoint = 0
                    self._client = self._new_client(self._bases[0])
        return self._client

    def _new_client(self, api_base: str) -> OpenAI:
        """Create bounded-retry transport for one summary endpoint."""
        # Load optional native dependencies only when this runtime path is used.
        # pylint: disable-next=import-outside-toplevel
        import httpx

        # Load optional native dependencies only when this runtime path is used.
        # pylint: disable-next=import-outside-toplevel
        from openai import OpenAI

        return OpenAI(
            base_url=api_base,
            api_key=self.api_key,
            timeout=httpx.Timeout(self.timeout, connect=self.connect_timeout),
            max_retries=3,
        )

    def _failover(self, failed_index: int) -> bool:
        """Advance one failed endpoint under a compare-and-swap lock."""
        self.client()
        if len(self._bases) < 2:
            return False
        with self._lock:
            if self._active_endpoint == failed_index:
                self._active_endpoint = (self._active_endpoint + 1) % len(
                    self._bases
                )
                self._client = self._new_client(
                    self._bases[self._active_endpoint]
                )
        return True

    def _complete(self, **kwargs: Any) -> ChatCompletion:
        """Retry a completion across endpoints on connection-level failures."""
        # Load optional native dependencies only when this runtime path is used.
        # pylint: disable-next=import-outside-toplevel
        from openai import (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
        )

        last_error: Exception | None = None
        for _ in range(len(self._bases) + 1 if self._bases else 1):
            self.client()
            endpoint_index = self._active_endpoint
            try:
                return self.client().chat.completions.create(**kwargs)
            except (
                APIConnectionError,
                APITimeoutError,
                InternalServerError,
            ) as error:
                last_error = error
                if not self._failover(endpoint_index):
                    break
        raise last_error  # type: ignore[misc]

    # -- cache

    def _key(
        self,
        tool: str,
        args: dict[str, Any],
        question: str,
        raw: str,
        focus: str,
    ) -> str:
        digest = hashlib.sha1()
        for part in (
            "query",
            self.model,
            str(self.max_tokens),
            "True",
            tool,
            json.dumps(args, sort_keys=True),
            question,
            focus,
            raw,
        ):
            digest.update(part.encode())
            digest.update(b"\x00")
        return digest.hexdigest()

    # -- the method

    def compress(
        self,
        tool: str,
        args: dict[str, Any],
        question: str,
        raw: str,
        focus: str = "",
    ) -> str:
        """Return a summary, or the original observation on summary failure."""
        if not self.enabled:
            return raw
        self.stats["n_obs"] += 1
        self.stats["obs_raw"] += ntok(raw)
        if ntok(raw) <= self.min_tokens:
            self.stats["obs_shown"] += ntok(raw)
            return raw
        if self.focus_mode != "implicit":
            focus = ""
        key = self._key(tool, args, question, raw, focus)
        path = (
            os.path.join(self.cache_dir, key + ".json")
            if self.cache_dir
            else None
        )
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as cache_file:
                    cached = json.load(cache_file)
                self.stats["n_sum"] += 1
                self.stats["sum_in"] += cached.get("pt", 0)
                self.stats["sum_out"] += cached.get("ct", 0)
                self.stats["sum_reasoning"] += cached.get("rt", 0)
                self.stats["obs_shown"] += ntok(cached["summary"])
                return cached["summary"]
            # Treat unreadable optional cache entries as misses,
            # without logging data.
            # Native failure boundary must preserve results and
            # accounting for any error.
            # pylint: disable-next=broad-exception-caught
            except Exception:  # noqa: BLE001, S110
                pass
        user = [f"TASK: {question}"]
        if focus:
            user.append(FOCUS_HINT.replace("{focus}", focus.strip()[:600]))
        user.append(
            f"TOOL CALL: {tool}({json.dumps(args, ensure_ascii=False)})"
        )
        user.append("RAW OUTPUT:")
        user.append(raw)
        try:
            response = self._complete(
                model=self.model,
                messages=[
                    {"role": "system", "content": _sys(bool(focus))},
                    {"role": "user", "content": "\n".join(user)},
                ],
                temperature=0.0,
                max_tokens=self.max_tokens,
                seed=0,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            summary = (response.choices[0].message.content or "").strip()
            prompt_tokens, completion_tokens = (
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
            )
            reasoning_tokens = _reasoning_tokens(response.usage)
        # Return the raw observation on any summary-generation failure.
        # Native failure boundary must preserve results and accounting
        # for any error.
        # pylint: disable-next=broad-exception-caught
        except Exception:  # noqa: BLE001
            self.stats["failures"] += 1
            self.stats["obs_shown"] += ntok(raw)
            return raw
        if not summary:
            self.stats["failures"] += 1
            self.stats["obs_shown"] += ntok(raw)
            return raw
        self.stats["n_sum"] += 1
        self.stats["sum_in"] += prompt_tokens
        self.stats["sum_out"] += completion_tokens
        self.stats["sum_reasoning"] += reasoning_tokens
        self.stats["obs_shown"] += ntok(summary)
        if path:
            temporary = f"{path}.{os.getpid()}.{threading.get_ident()}"
            try:
                with open(temporary, "w", encoding="utf-8") as cache_file:
                    json.dump(
                        {
                            "summary": summary,
                            "pt": prompt_tokens,
                            "ct": completion_tokens,
                            "rt": reasoning_tokens,
                        },
                        cache_file,
                        ensure_ascii=False,
                    )
                os.replace(temporary, path)
            # Optional cache writes must not change the returned summary.
            # Native failure boundary must preserve results and
            # accounting for any error.
            # pylint: disable-next=broad-exception-caught
            except Exception:  # noqa: BLE001, S110
                pass
        return summary


# Agents


class HookedAgent(InteractiveAgent):
    """Hook native observation formatting for context-policy adapters.

    Subclasses ``InteractiveAgent``, not ``DefaultAgent``: Harbor passes
    ``--yolo`` and
    ``run/mini.py`` builds the agent with ``default_type="interactive"``, so
    ``DefaultAgent.execute_actions`` never runs.

    Wraps the model's observation formatter rather than overriding
    ``execute_actions``:
    ``DefaultAgent.execute_actions`` and both call sites in ``InteractiveAgent``
    funnel through
    it, so one wrapper covers every path while ``InteractiveAgent``'s
    try/finally and
    ``Submitted`` handling stay untouched.

    The hook sees the raw, bounded (<=128KB) tool output *before* the
    observation template's
    10,000-character head/tail truncation, which is where an
    observation-compression method
    belongs. It never sees a submission: ``environments/local.py`` raises
    ``Submitted`` from
    inside ``env.execute()``, so the final patch bypasses this path entirely.
    """

    METHOD = "none"

    def __init__(
        self, *args: Any, config_class: type = HookedAgentConfig, **kwargs: Any
    ) -> None:
        """Wrap observation formatting without replacing native execution."""
        super().__init__(*args, config_class=config_class, **kwargs)
        self._setup_compressor()
        original = self.model.format_observation_messages

        def hooked(
            message: dict[str, Any],
            outputs: list[dict[str, Any]],
            template_vars: dict[str, Any] | None = None,
        ) -> list[dict[str, Any]]:
            try:
                self._compress_outputs(message, outputs, template_vars)
            # A compression failure must not break the native
            # observation callback.
            # Native failure boundary must preserve results and
            # accounting for any error.
            # pylint: disable-next=broad-exception-caught
            except Exception as e:  # noqa: BLE001
                self.logger.warning(
                    f"observation compression failed, using raw output: {e}"
                )
            return original(message, outputs, template_vars)

        self.model.format_observation_messages = hooked

    # -- subclass interface

    def _setup_compressor(self) -> None:
        raise NotImplementedError

    @property
    def _enabled(self) -> bool:
        raise NotImplementedError

    def _compress(
        self, command: str, raw: str, message: dict, task: str
    ) -> str:
        """Return the summary, preserving ``raw`` unchanged on any failure."""
        raise NotImplementedError

    def _compress_stats(self) -> dict:
        raise NotImplementedError

    def _compress_config(self) -> dict:
        raise NotImplementedError

    # -- the hook

    def _compress_outputs(
        self, message: dict, outputs: list[dict], template_vars: dict | None
    ) -> None:
        if not self._enabled or not outputs:
            return
        task = (template_vars or {}).get("task", "")
        actions = message.get("extra", {}).get("actions", [])
        for action, output in zip(actions, outputs):
            raw = output.get("output", "")
            if not raw:
                continue
            shown = self._compress(
                action.get("command", ""), raw, message, task
            )
            if shown == raw:
                continue
            # actions_toolcall.py sets raw_output from output["output"] and then
            # splats
            # output["extra"] over it, so this keeps the original text in the
            # trajectory
            # instead of letting raw_output silently become the compressed view.
            extra = output.setdefault("extra", {})
            extra.update(
                raw_output=raw,
                obs_compressed=True,
                obs_raw_chars=len(raw),
                obs_shown_chars=len(shown),
            )
            output["output"] = shown

    def serialize(self, *extra_dicts: dict[str, Any]) -> dict[str, Any]:
        """Serialize policy accounting and remove nested API credentials."""
        data = super().serialize(
            {
                "info": {
                    "obs_compress": {
                        "method": self.METHOD,
                        "config": self._compress_config(),
                        "stats": self._compress_stats(),
                    }
                }
            },
            *extra_dicts,
        )
        # DefaultAgent.serialize dumps the whole agent config, which nests our
        # method config --
        # api_key included. Trajectories are written to shared storage, so scrub
        # it there too,
        # not only in the copy _compress_config() returns.
        _scrub_api_keys(
            ((data.get("info") or {}).get("config") or {}).get("agent")
        )
        return data


class OursAgent(HookedAgent):
    """Summarize each observation against the task and native tool call."""

    METHOD = "ours"

    def _setup_compressor(self) -> None:
        self._compressor = ObsCompressor(
            self.config.obs_compress, default_model=self.model.config.model_name
        )

    @property
    def _enabled(self) -> bool:
        return self._compressor.enabled

    def _compress(
        self, command: str, raw: str, message: dict, task: str
    ) -> str:
        args = {"command": command}
        focus = ""
        if self._compressor.focus_mode == "implicit":
            # The agent's own words right before it issued this call: its
            # current sub-goal. The
            # task alone is too coarse -- every step needs a different
            # intermediate fact. Same
            # definition as tool-efficient-pre-big/src/agent.py.
            thought = (get_content_string(message) or "").strip()[-400:]
            focus = " | ".join(
                x for x in (thought, json.dumps(args, ensure_ascii=False)) if x
            )
        return self._compressor.compress("bash", args, task, raw, focus=focus)

    def _compress_stats(self) -> dict:
        return dict(self._compressor.stats)

    def _compress_config(self) -> dict:
        return self.config.obs_compress.model_dump(
            mode="json", exclude={"api_key"}
        )
