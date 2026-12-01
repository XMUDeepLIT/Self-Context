"""Harbor-installed SPELL agent for Terminal-Bench tasks.

Runs an offline Java/Clojure bundle inside the task environment.
"""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from typing import Any

from harbor.agents.installed.base import (
    BaseInstalledAgent,
    NonZeroAgentExitCodeError,
)
from harbor.models.agent.context import AgentContext
from harbor.models.trial.paths import EnvironmentPaths

from baselines.spell.resources import validate_resources

SB = Path(__file__).resolve().parent
DEFAULT_BUNDLE = SB / "bundle" / "spell-bundle.tar"
MUSL_SHIM = Path(os.environ["SELF_CONTEXT_SHIM"])
AGENT_PROFILE = "/opt/spell/config/agent-profiles/io-tc.agent.edn"


class SpellTBAgent(BaseInstalledAgent):
    """Run the offline SPELL bundle in the native task sandbox."""

    _REQ = "spell-request.json"
    _RESP = "spell-response.json"
    _OUT = "spell-output.txt"

    # Preserve the installed-agent positional and keyword constructor contract.
    # pylint: disable-next=keyword-arg-before-vararg
    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        api_base: str = os.environ["SELF_CONTEXT_API_BASE"],
        # Keep the native callback signature, including unused parameters.
        # pylint: disable-next=unused-argument
        priority: str = "low",
        # step limit: max nested model turns (= our 100-step cap)
        depth: int = 100,
        budget: float = 0.0,  # USD cap; 0 = none (paper: $5 at GPT-5.4 prices)
        # Native Harbor adapter uses 600 seconds per shell command.
        sh_timeout: int = 600,
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 32768,
        enable_thinking: bool = True,
        request_timeout_sec: int = 604800,
        trace: bool = True,
        java_opts: str | None = None,
        bundle_path: str | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Capture explicit native runtime, sampling, and bundle settings."""
        super().__init__(
            *args, logs_dir=logs_dir, model_name=model_name, **kwargs
        )
        self.api_base = api_base
        # 10-16 15:10: the user moved Spell to the normal lane. The job configs
        # still say "low"
        # (changing them would break harbor resume matching), so the adapter
        # overrides it here;
        # SPELL_ROUTER_PRIORITY can set it explicitly.
        self.priority = os.environ.get("SPELL_ROUTER_PRIORITY", "normal")
        self.depth = int(depth) if depth else None
        self.budget = float(budget or 0.0)
        self.sh_timeout = int(sh_timeout)
        self.sampling = {
            "temperature": float(temperature),
            "top_p": float(top_p),
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        self.max_tokens = int(max_tokens)
        self.request_timeout_sec = int(request_timeout_sec)
        self.trace = str(trace).lower() in {"1", "true", "yes", "on"}
        self.java_opts = java_opts
        self.bundle_path = Path(bundle_path) if bundle_path else DEFAULT_BUNDLE

    @staticmethod
    def name() -> str:
        """Return the registered Harbor agent name."""
        return "spell"

    def version(self) -> str | None:
        """Return the pinned SPELL revision and native transport adaptation."""
        return "spell-29cc920+openai-chat-tc"

    def _served_model(self) -> str:
        m = self.model_name or "Qwen3.8-27B"
        return m.split("/", 1)[1] if "/" in m else m

    def _env(self) -> dict[str, str]:

        key = os.environ["OPENAI_API_KEY"]
        env = {
            "SPELL_CHAT_BASE_URL": self.api_base,
            "SPELL_CHAT_API_KEY": key,
            "SPELL_CHAT_EXTRA_HEADERS": json.dumps(
                {"x-router-priority": self.priority}
            ),
            "SPELL_CHAT_EXTRA_BODY": json.dumps(self.sampling),
            "SPELL_CHAT_MAX_TOKENS": str(self.max_tokens),
            "SPELL_CHAT_TIMEOUT_SEC": str(self.request_timeout_sec),
            "SPELL_SH_TIMEOUT": str(self.sh_timeout),
            # (no NO_PROXY here: the JVM HttpClient ignores proxy env vars, and
            # io/sh commands
            # must inherit the job config's full NO_PROXY list like every other
            # method)
        }
        if self.java_opts:
            env["SPELL_JAVA_OPTS"] = self.java_opts
        return env

    async def install(self, environment: Any) -> None:
        """Upload the JVM bundle and apply its libc compatibility shim."""
        validate_resources(bundle_path=self.bundle_path)
        await self.exec_as_root(
            environment,
            command="mkdir -p /opt /tmp/harbor-spell && rm -rf /opt/spell",
        )
        await environment.upload_file(
            self.bundle_path, "/tmp/harbor-spell/spell-bundle.tar"
        )
        # 10-16: the jlink'd JRE is glibc-linked; on musl (Alpine) images give
        # it a private glibc
        # (swepro/musl_shim: no-op on glibc images, image's own /lib /lib64
        # untouched).
        await environment.upload_dir(MUSL_SHIM, "/tmp/harbor-spell-shim")
        await self.exec_as_root(
            environment,
            command="tar -xf /tmp/harbor-spell/spell-bundle.tar "
            "-C /opt && rm -rf /tmp/harbor-spell"
            " && chmod -R a+rX /opt/spell"
            " && sh /tmp/harbor-spell-shim/musl_shim.sh /tmp/harbor-spell-shim"
            " $(find /opt/spell/jre/bin -type f -perm -u+x)"
            " && /opt/spell/jre/bin/java -version 2>&1 | head -1",
            timeout_sec=600,
        )

    async def run(
        self, instruction: str, environment: Any, context: AgentContext
    ) -> None:
        """Run SPELL and retain its native response files."""
        prompt = self.render_instruction(instruction)
        agent_dir = Path(EnvironmentPaths.agent_dir)
        req = {
            "mode": "spell",
            "model": f"openai-chat-tc:{self._served_model()}",
            "agent_profile": AGENT_PROFILE,
            "prompt": prompt,
            "budget": self.budget,
        }
        if self.depth:
            req["depth"] = self.depth
        if self.trace:
            req["trace"] = True
            req["trace_dir"] = str(agent_dir / "spell-trace")
        (self.logs_dir / self._REQ).write_text(
            json.dumps(req, ensure_ascii=False, indent=1)
        )
        d = shlex.quote(str(agent_dir))
        cmd = (
            f"mkdir -p {d} && cat > {d}/{self._REQ} <<'SPELL_PAYLOAD_EOF'\n"
            f"{json.dumps(req, ensure_ascii=False)}\n"
            "SPELL_PAYLOAD_EOF\n"
            f"/opt/spell/bin/spell-bench "
            f"--request "
            f"{d}/{self._REQ} "
            f"--response "
            f"{d}/{self._RESP}"
            f' > {d}/{self._OUT} 2>&1; echo "spell-bench exit $?"'
            f" >> {d}/{self._OUT}; true"
        )
        await environment.exec(command=cmd, env=self._env())
        resp = self._read_response()
        if resp is None or (not resp.get("ok") and not self._calls(resp)):
            # never reached the model: infrastructure failure, let harbor/gap
            # re-runs retry it
            tail = ""
            p = self.logs_dir / self._OUT
            if p.exists():
                tail = p.read_text(errors="replace")[-1500:]
            raise NonZeroAgentExitCodeError(
                f"Spell made no model call; output tail:\n{tail}"
            )

    def _read_response(self) -> dict | None:
        p = self.logs_dir / self._RESP
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    @staticmethod
    def _calls(resp: dict) -> int:
        return int(
            (((resp.get("usage") or {}).get("total") or {}).get("calls")) or 0
        )

    def populate_context_post_run(self, context: AgentContext) -> None:
        """Copy actual SPELL usage and terminal metadata into Harbor context."""
        resp = self._read_response() or {}
        tot = (resp.get("usage") or {}).get("total") or {}
        if tot:
            context.n_input_tokens = int(
                tot.get("uncached_input_tokens", 0)
            ) + int(tot.get("cached_input_tokens", 0))
            context.n_cache_tokens = int(tot.get("cached_input_tokens", 0))
            context.n_output_tokens = int(
                tot.get("visible_output_tokens", 0)
            ) + int(tot.get("reasoning_output_tokens", 0))
            context.cost_usd = 0.0
        md = dict(context.metadata or {})
        md.update(
            {
                "agent": "spell",
                "transport": "openai-chat-tc",
                "priority": self.priority,
                "depth_limit": self.depth,
                "budget_usd": self.budget,
                "sh_timeout": self.sh_timeout,
                "spell_ok": resp.get("ok"),
                "spell_error_type": resp.get("error_type"),
                "spell_error": (resp.get("error") or "")[:2000] or None,
                "spell_result_preview": (resp.get("result") or "")[:1000]
                or None,
                "n_lm_calls": int(tot.get("calls", 0)) if tot else 0,
                "latency_ms": resp.get("latency_ms"),
            }
        )
        context.metadata = md
