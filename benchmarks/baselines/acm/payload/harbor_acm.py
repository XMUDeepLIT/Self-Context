"""ACM memory tools for the native mini-swe-agent harness.

ACM gives the agent two tools that act on its own conversation instead of on the
shell:
``manage_context()`` archives the messages since the last call and replaces them
with a summary,
and ``query_memory(summary_id, query)`` reads an archive back. Unlike our method
and TACO this is
not an observation hook -- it changes what tools exist -- so it needs a model
subclass (tool list
and parser) as well as an agent subclass (routing and handlers).

The tool schemas and both prompts are copied verbatim from
acm/src/{tools,prompts}.py so this row
measures ACM's method and not a paraphrase of it. The ACM row is deliberately
*Base*: the
post-trained ACM weights exist only as a BrowseComp-search-specific 9B, so a
trained variant
could not be run for the other two models and the row would not be comparable
across the table.

Known domain mismatch, recorded rather than patched: ACM's summariser prompt is
written for
document search (it asks for ``[docid]`` citations and "search vocabulary").
Keeping it byte
identical preserves comparability with the BrowseComp-Plus numbers; the same
trade-off was taken
for our method's summariser prompt.
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import litellm
from harbor_hooked_agent import HookedAgent, HookedAgentConfig
from minisweagent.exceptions import FormatError
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from openai import OpenAI


# Tool schemas -- verbatim from acm/src/tools.py

MANAGE_CONTEXT_TOOL = {
    "type": "function",
    "function": {
        "name": "manage_context",
        "description": """\
Compress your working memory. Call this when context is filling up with dead ends, duplicates, or detail you no longer need verbatim.

The system automatically picks the range to compress: everything since your last manage_context call (or since the start of the investigation if this is your first call) up to (but not including) the message that issued this tool call. The system prompt and the original question are always preserved. The original messages in the compressed range are saved to disk as summary_{summary_id}.json (retrievable later with query_memory(summary_id, query)), and a fresh summary — focused on paths explored, reasoning, and conclusions — is returned as the tool result.

The summary text is prefixed with "[summary_id: N]" so you can refer to it directly in subsequent reasoning and pull the raw content back via query_memory(summary_id=N, ...).

This tool takes no arguments.""",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

QUERY_MEMORY_TOOL = {
    "type": "function",
    "function": {
        "name": "query_memory",
        "description": (
            "Retrieve detailed information from a pre"
            "viously compressed summary. Each manage_"
            "context call returns a summary prefixed "
            "with [summary_id: N] and saves the origi"
            "nal messages to disk as summary_{N}.json"
            ". This tool loads summary_{summary_id}.j"
            "son and uses an LLM to extract informati"
            "on matching your query from the original"
            " (uncompressed) content.\n\nDO NOT CALL TH"
            "IS TOOL until at least one manage_contex"
            "t call has produced a summary_id."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "summary_id": {
                    "type": "integer",
                    "description": (
                        "The summary_id (as shown in the [summary"
                        "_id: N] prefix of a prior manage_context"
                        " summary) whose original content should "
                        "be searched."
                    ),
                },
                "query": {
                    "type": "string",
                    "description": "What specific information to extract from "
                    "the original messages of that summary.",
                },
            },
            "required": ["summary_id", "query"],
        },
    },
}

MEMORY_TOOL_NAMES = {"manage_context", "query_memory"}


# Prompts -- verbatim from acm/src/prompts.py

_SUMMARY_INSTRUCTION = """\
Original question: {question}

Conversation to compress:

{conversation}

Compress the conversation above into a working-memory entry. This entry
replaces the archived messages in the agent's working context; future
calls to query_memory(summary_id, query) will search this text.

Coverage:
- Knowledge state — facts established with [docid] citations, candidate
  answers and the evidence supporting or contradicting each, hypotheses
  already ruled out with the [docid] that eliminated them, and remaining
  open sub-questions.
- Thoughts — a concise distillation of the most recent reasoning chain
  from the latest assistant turns (what direction the agent has converged
  on and why), AND the concrete next step the agent should take after
  this compression (specific search vocabulary / document to fetch /
  memory query — not a generic "continue searching").

Output exactly one <memory>...</memory> block with the two sections in
this order:

<memory>
## Knowledge state
<facts, candidates, eliminated hypotheses, open sub-questions, in short prose>

## Thoughts
<a few sentences distilling the latest reasoning thread, followed by 1-2
sentences naming the concrete next step>
</memory>

- ≤ 4096 tokens total inside the block, so try to be concise but still cover all the important information.
- Preserve identifiers verbatim — docid, named entities, dates, numbers.
- Do not enumerate every search query or docid you tried.
- After closing the chat-template-opened `</think>`, your very next token
  must be `<memory>`. Do NOT emit any preamble between `</think>` and
  `<memory>` — no `Thinking Process:` heading, no numbered planning list,
  no `Analysis:` / `Plan:` / `Let me ...` lead-in, no re-stated rules,
  no re-quoted question. Plan inside `<think>` if you need to plan;
  the visible output starts directly with `<memory>` and ends with
  `</memory>`."""

QUERY_MEMORY_PROMPT = (
    "Saved messages under summary_id={summary"
    "_id}:\n\n{history}\n\nRecall request — extra"
    "ct content relevant to: {query}\n\nOutput "
    "format (strict):\n- Put any internal reas"
    "oning inside <think>...</think> — these "
    "will be stripped.\n- After </think>, writ"
    "e the recall as compact bullets only. No"
    " prose preamble. No restatement of the q"
    'uery. No address to the reader (no "the '
    'user", "the agent", "you").\n- Each bulle'
    "t must carry concrete identifiers (docid"
    "s, URLs, numbers, names) verbatim — neve"
    "r paraphrase numerical evidence.\n- Group"
    " into up to three sections (omit any tha"
    "t are empty):\n  - **Relevant findings:**"
    " facts that bear on the query, with supp"
    "orting docids/URLs.\n  - **Dead ends:** q"
    "ueries / docids / hypotheses tried that "
    "produced nothing.\n  - **Open / unresolve"
    "d:** most promising direction still to v"
    "erify.\n- If nothing in the saved message"
    "s is relevant, output exactly: `(nothing"
    " relevant under summary_id={summary_id})"
    "`."
)

_SUMMARIZER_MAX_TOKENS = 4096
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_MEMORY_RE = re.compile(r"<memory>(.*?)</memory>", re.DOTALL | re.IGNORECASE)


def _strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text or "")


def _extract_memory(text: str) -> tuple[str, bool]:
    """Extract the memory block as in acm/src/runner.py."""
    match = _MEMORY_RE.search(text)
    if match:
        content = match.group(1).strip()
        if (
            len(content) >= 50
            and "<memory>" not in content
            and "</think>" not in content
        ):
            return content, True
    return text.strip(), False


# Model: the tool list and the parser both have to change


def parse_acm_actions(
    response: Any,
    *,
    format_error_template: str,
    template_kwargs: dict[str, Any],
) -> list[dict[str, Any]]:
    """Like ``parse_toolcall_actions`` but with the two memory tools allowed.

    bash actions keep their shape (``command``) so the environment and every
    existing template
    still work; memory actions carry ``tool``/``args`` and are routed inside the
    agent.
    """
    # Load optional native dependencies only when this runtime path is used.
    # pylint: disable-next=import-outside-toplevel
    from jinja2 import StrictUndefined, Template

    def _format_error(error: str, has_tool_calls: bool) -> FormatError:
        return FormatError(
            {
                "role": "user",
                "content": Template(
                    format_error_template, undefined=StrictUndefined
                ).render(
                    error=error,
                    actions=[],
                    has_tool_calls=has_tool_calls,
                    **template_kwargs,
                ),
                "extra": {"interrupt_type": "FormatError"},
            }
        )

    tool_calls = response.choices[0].message.tool_calls or []
    if not tool_calls:
        raise _format_error(
            "No tool calls found in the response. Every "
            "response MUST include at least one tool "
            "call.",
            False,
        )
    actions = []
    for tool_call in tool_calls:
        name = tool_call.function.name
        try:
            arguments = json.loads(tool_call.function.arguments or "{}")
        # Translate any native argument-decoder failure into FormatError.
        except Exception as error:  # noqa: BLE001
            # Keep the native exception translation and implicit
            # traceback contract.
            # pylint: disable-next=raise-missing-from
            raise _format_error(
                f"Error parsing tool call arguments: {error}.", True
            )
        if not isinstance(arguments, dict):
            raise _format_error(
                "Tool call arguments must be a JSON object.", True
            )
        if name == "bash":
            if "command" not in arguments:
                raise _format_error(
                    "Missing 'command' argument in bash tool call.", True
                )
            actions.append(
                {"command": arguments["command"], "tool_call_id": tool_call.id}
            )
        elif name == "manage_context":
            # A memory action still carries `command` because
            # InteractiveAgent.execute_actions
            # reads action["command"] for its confirmation prompt; it is display
            # text only.
            actions.append(
                {
                    "command": "manage_context()",
                    "tool": name,
                    "args": arguments,
                    "tool_call_id": tool_call.id,
                }
            )
        elif name == "query_memory":
            if "summary_id" not in arguments or "query" not in arguments:
                raise _format_error(
                    "query_memory requires both 'summary_id' and "
                    "'query' arguments.",
                    True,
                )
            actions.append(
                {
                    "command": f"query_memory({arguments["summary_id"]})",
                    "tool": name,
                    "args": arguments,
                    "tool_call_id": tool_call.id,
                }
            )
        else:
            raise _format_error(
                f"Unknown "
                f"tool "
                f"'{name}'. "
                f"Available "
                f"tools: "
                f"bash, "
                f"manage_context, "
                f"query_memory.",
                True,
            )
    return actions


def _conversation_text(messages: list[dict[str, Any]]) -> str:
    """Render archived messages for the ACM summarizer."""
    return "\n\n".join(
        f"[{message.get("role", "?")}] {message.get("content", "") or ""}"
        for message in messages
    )


def _tool_result(output: str) -> dict[str, Any]:
    """Return the native environment result for a memory tool."""
    return {"output": output, "returncode": 0, "exception_info": ""}


class AcmModel(LitellmModel):
    """Advertises the memory tools and accepts them back."""

    def _query(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        try:
            return litellm.completion(
                model=self.config.model_name,
                messages=messages,
                tools=[BASH_TOOL, MANAGE_CONTEXT_TOOL, QUERY_MEMORY_TOOL],
                **(self.config.model_kwargs | kwargs),
            )
        except litellm.exceptions.AuthenticationError as e:
            e.message += (
                " You can permanently set your API key with "
                "`mini-extra config set KEY VALUE`."
            )
            raise

    def _parse_actions(self, response: Any) -> list[dict[str, Any]]:
        return parse_acm_actions(
            response,
            format_error_template=self.config.format_error_template,
            template_kwargs={
                "finish_reason": response.choices[0].finish_reason
            },
        )


# Agent


class AcmConfig(BaseModel):
    """Configure ACM summary transport and per-call output limits."""

    enabled: bool = False
    model: str = ""
    """Summariser model. Empty means the agent's own served model."""
    api_base: str = ""
    api_key: str = ""
    max_tokens: int = _SUMMARIZER_MAX_TOKENS
    summary_dir: str = "/tmp/acm-summaries"
    """Archive directory for manage_context and query_memory."""
    timeout: float = 600.0
    connect_timeout: float = 15.0


class AcmAgentConfig(HookedAgentConfig):
    """Add ACM memory settings to the native actor configuration."""

    acm: AcmConfig = Field(default_factory=AcmConfig)


class AcmAgent(HookedAgent):
    """Route ACM memory tools without changing native shell execution."""

    METHOD = "acm"

    def __init__(
        self, *args: Any, config_class: type = AcmAgentConfig, **kwargs: Any
    ) -> None:
        """Route memory tools while retaining the native shell executor."""
        super().__init__(*args, config_class=config_class, **kwargs)
        # Route memory actions away from the shell. Wrapping env.execute mirrors
        # how HookedAgent
        # wraps the model's observation formatter, so InteractiveAgent's
        # execute_actions --
        # including its try/finally and Submitted handling -- stays untouched.
        original_execute = self.env.execute

        def routed(
            action: dict[str, Any], cwd: str = "", **kwargs: Any
        ) -> dict[str, Any]:
            tool = action.get("tool")
            if tool == "manage_context":
                return self._handle_manage_context(action)
            if tool == "query_memory":
                return self._handle_query_memory(action)
            return original_execute(action, cwd, **kwargs)

        self.env.execute = routed

    # -- HookedAgent interface

    def _setup_compressor(self) -> None:
        cfg = self.config.acm
        self._acm_stats = {
            "n_obs": 0,
            "n_sum": 0,
            "obs_raw": 0,
            "obs_shown": 0,
            "sum_in": 0,
            "sum_out": 0,
            "sum_reasoning": 0,
            "failures": 0,
            "manage_context_calls": 0,
            "query_memory_calls": 0,
            "messages_archived": 0,
            "parse_failures": 0,
        }
        self._summary_id = 0
        # Everything before this index is already summarised (or is
        # system/instance prompt).
        self._boundary = 2
        self._client: OpenAI | None = None
        self._lock = threading.Lock()
        if cfg.enabled:
            Path(cfg.summary_dir).mkdir(parents=True, exist_ok=True)

    @property
    def _enabled(self) -> bool:
        # ACM does not compress observations; it compresses history through a
        # tool. The
        # observation hook stays inert so this row differs from the baseline
        # only in the tools.
        return False

    def _compress(
        self, command: str, raw: str, message: dict, task: str
    ) -> str:
        return raw

    def _compress_stats(self) -> dict:
        return dict(self._acm_stats)

    def _compress_config(self) -> dict:
        return self.config.acm.model_dump(mode="json", exclude={"api_key"})

    # -- summariser transport

    def _llm(self, prompt: str) -> str:
        settings = self.config.acm
        if self._client is None:
            with self._lock:
                if self._client is None:
                    # Load optional native dependencies
                    # only when this runtime path is used.
                    # pylint: disable-next=import-outside-toplevel
                    import httpx

                    # Load optional native dependencies
                    # only when this runtime path is used.
                    # pylint: disable-next=import-outside-toplevel
                    from openai import OpenAI

                    api_base = (
                        settings.api_base
                        or os.environ.get("OPENAI_API_BASE")
                        or os.environ.get("OPENAI_BASE_URL")
                        or ""
                    )
                    self._client = OpenAI(
                        base_url=api_base,
                        api_key=settings.api_key
                        or os.environ.get("OPENAI_API_KEY")
                        or "EMPTY",
                        timeout=httpx.Timeout(
                            settings.timeout, connect=settings.connect_timeout
                        ),
                        max_retries=3,
                    )
        model = settings.model or self.model.config.model_name.split("/", 1)[-1]
        response = self._client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=settings.max_tokens,
            seed=0,
        )
        self._acm_stats["sum_in"] += response.usage.prompt_tokens
        self._acm_stats["sum_out"] += response.usage.completion_tokens
        self._acm_stats["n_sum"] += 1
        return response.choices[0].message.content or ""

    # -- manage_context

    # Keep the native callback signature, including unused parameters.
    # pylint: disable-next=unused-argument
    def _handle_manage_context(self, action: dict) -> dict:
        """Archive the completed message range and return its summary.

        ``assistant_pos`` is the message that issued this call: query() appended
        it before
        execute_actions ran, and its tool result has not been appended yet. This
        is the same
        half-open range acm/src/runner.py::_handle_manage_context uses.
        """
        assistant_pos = len(self.messages) - 1
        start, end = self._boundary, assistant_pos
        if end <= start:
            return _tool_result(
                "Error: nothing to compress. There are no "
                "messages between your "
                "previous manage_context call and this one."
            )
        if not self._range_is_pairable(start, end):
            # Never send a history where an assistant tool_calls message lost
            # its tool result:
            # the API rejects it and the episode dies for a reason that looks
            # like the method.
            self._acm_stats["failures"] += 1
            return _tool_result(
                "Error: manage_context could not compress a "
                "clean message range."
            )

        conversation = _conversation_text(self.messages[start:end])
        summary_id = self._summary_id + 1
        try:
            raw = self._llm(
                _SUMMARY_INSTRUCTION.format(
                    question=self.extra_template_vars.get("task", ""),
                    conversation=conversation,
                )
            )
            summary, parse_ok = _extract_memory(_strip_thinking(raw))
        # Return a native tool error without discarding history on failure.
        # Native failure boundary must preserve results and accounting
        # for any error.
        # pylint: disable-next=broad-exception-caught
        except Exception as e:  # noqa: BLE001
            self._acm_stats["failures"] += 1
            self.logger.warning(f"manage_context summariser failed: {e}")
            return _tool_result(
                f"Error: manage_context failed ({e}); nothing was compressed."
            )
        if not summary:
            self._acm_stats["failures"] += 1
            return _tool_result(
                "Error: manage_context produced an empty "
                "summary; nothing was compressed."
            )
        if not parse_ok:
            self._acm_stats["parse_failures"] += 1

        archive = (
            Path(self.config.acm.summary_dir) / f"summary_{summary_id}.json"
        )
        try:
            archive.write_text(
                json.dumps(
                    self.messages[start:end], ensure_ascii=False, default=str
                )
            )
        # Return a native tool error without discarding history on failure.
        # Native failure boundary must preserve results and accounting
        # for any error.
        # pylint: disable-next=broad-exception-caught
        except Exception as e:  # noqa: BLE001
            self._acm_stats["failures"] += 1
            self.logger.warning(
                f"manage_context could not archive messages: {e}"
            )
            return _tool_result(
                f"Error: archive failed ({e}); nothing was compressed."
            )

        archived = end - start
        del self.messages[start:end]
        self._summary_id = summary_id
        self._acm_stats["manage_context_calls"] += 1
        self._acm_stats["messages_archived"] += archived
        # The next range starts after the tool result about to be appended for
        # this call.
        self._boundary = len(self.messages) + 1
        return _tool_result(f"[summary_id: {summary_id}] {summary}")

    def _range_is_pairable(self, start: int, end: int) -> bool:
        """Check that removing the range keeps native tool-call pairs intact.

        The range always begins just after a tool result and ends just before
        the assistant
        message that requested compression, so complete turns fall inside it --
        but assert it
        rather than trust it, because a violation surfaces as an opaque 400 from
        the endpoint.
        """
        open_ids: set[str] = set()
        for msg in self.messages[start:end]:
            for call in msg.get("tool_calls") or []:
                open_ids.add(call["id"] if isinstance(call, dict) else call.id)
            if msg.get("role") == "tool":
                open_ids.discard(msg.get("tool_call_id"))
        if open_ids:
            return False
        # Nothing after the range may answer a tool call from inside it.
        for msg in self.messages[end:]:
            if (
                msg.get("role") == "tool"
                and msg.get("tool_call_id") in open_ids
            ):
                return False
        return True

    # -- query_memory

    def _handle_query_memory(self, action: dict) -> dict:
        args = action.get("args") or {}
        summary_id, query = args.get("summary_id"), args.get("query", "")
        archive = (
            Path(self.config.acm.summary_dir) / f"summary_{summary_id}.json"
        )
        if not archive.exists():
            return _tool_result(
                f"Error: "
                f"no "
                f"summary_{summary_id}.json; "
                f"call "
                f"manage_context "
                f"first."
            )
        try:
            messages = json.loads(archive.read_text())
            history = _conversation_text(messages)
            raw = self._llm(
                QUERY_MEMORY_PROMPT.format(
                    summary_id=summary_id, history=history, query=query
                )
            )
            result = _strip_thinking(raw).strip()
        # Return a native tool error on archive or summary-transport failure.
        # Native failure boundary must preserve results and accounting
        # for any error.
        # pylint: disable-next=broad-exception-caught
        except Exception as e:  # noqa: BLE001
            self._acm_stats["failures"] += 1
            self.logger.warning(f"query_memory failed: {e}")
            return _tool_result(f"Error: query_memory failed ({e}).")
        self._acm_stats["query_memory_calls"] += 1
        return _tool_result(
            f"[query_memory: summary_id={summary_id}]\n\n{result}"
        )
