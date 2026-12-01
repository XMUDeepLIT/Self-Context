"""Load agent configuration and policy payloads with the offline installer."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import override

from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from harnesses.native.offline_agent import (
    MiniSweAgentOffline as MiniSweAgentLocal,
)

# Explicit policy payload assembled by the parent CLI, including dependencies.
PAYLOAD_DIR = Path(os.environ["NATIVE_POLICY_PAYLOAD"])
REMOTE_CONFIG_DIR = "/tmp/mswea-config"

# TACO evolves a rule pool shared across the tasks of one experiment. Upstream's
# terminus-2 keeps
# it on the host because it runs there; an installed agent runs inside the task
# container, so the
# adapter carries the pool in and merges the evolved pool back out under
# RuleCache's file lock.
TACO_RULES_FILE = "compression_rules_cache.json"
TACO_RULES_IN = "taco_rules_in.json"
TACO_RULES_OUT = "taco_rules_out.json"


class MiniSweAgentOurs(MiniSweAgentLocal):
    """Run mini-swe-agent with the supplied context policy configuration."""

    def __init__(self, *args, config_file: str | None = None, **kwargs) -> None:
        """Load MSA_CONFIG when config and config_file are omitted."""
        if config_file is None and kwargs.get("config") is None:
            config_file = os.environ.get("MSA_CONFIG") or None
            if config_file is None:
                raise ValueError(
                    "Missing agent config: pass config_file= or set MSA_CONFIG."
                )
            if not Path(config_file).is_file():
                raise FileNotFoundError(
                    f"MSA_CONFIG points at a missing file: {config_file}"
                )
        super().__init__(*args, config_file=config_file, **kwargs)

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        await super().install(environment)
        # Upstream's run() does `mkdir -p` on this directory and then writes its
        # own files into
        # it, so seeding it here is additive in both directions.
        await environment.upload_dir(PAYLOAD_DIR, REMOTE_CONFIG_DIR)
        if self._uses_taco:
            # Uploaded as a file, never interpolated into a command. TACO's rule
            # pool grows across
            # the tasks of an experiment, and Linux caps a single argv entry at
            # MAX_ARG_STRLEN
            # (128 KiB) -- well under ARG_MAX. A heredoc here therefore starts
            # failing with
            # "[Errno 7] Argument list too long" once the pool crosses that
            # size, and it fails
            # progressively: the later a task runs, the larger the pool, so the
            # surviving trials
            # are the early ones rather than a random sample.
            rules = self._experiment_rules_path()
            with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False, encoding="utf-8"
            ) as handle:
                handle.write(rules.read_text() if rules.exists() else "{}")
                staged = Path(handle.name)
            try:
                await environment.upload_file(
                    staged, f"{REMOTE_CONFIG_DIR}/{TACO_RULES_IN}"
                )
            finally:
                staged.unlink(missing_ok=True)

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        if self._uses_taco:
            self._merge_taco_rules()
        super().populate_context_post_run(context)

    # -- TACO rule pool
    # ------------------------------------------------------------------------
    @property
    def _uses_taco(self) -> bool:
        """Whether this run's config selects a TACO agent.

        The agent config yaml is the only signal the adapter gets, and it names
        the package
        literally (`taco_compress.taco_agent.TacoAgent`). Checking it keeps the
        rule-pool
        plumbing out of every other row.
        """
        return bool(self._config_yaml) and "taco_compress" in self._config_yaml

    def _experiment_rules_path(self) -> Path:
        """The pool shared by every task of one job.

        `logs_dir` is `<job>/<task>__<id>/agent`, so its grandparent is the job
        directory -- the
        same scope upstream's terminus-2 uses for its experiment cache.
        """
        return self.logs_dir.parent.parent / TACO_RULES_FILE

    def _merge_taco_rules(self) -> None:
        """Merge the container's evolved rules into the experiment pool.

        Uses TACO's own `RuleCache.save`, so the cross-task confidence fusion,
        the frozen-rule
        degradation and the exclusive file lock are TACO's, applied once per
        task.
        """
        produced = self.logs_dir / TACO_RULES_OUT
        if not produced.exists():
            return
        try:
            if str(PAYLOAD_DIR) not in sys.path:
                sys.path.insert(0, str(PAYLOAD_DIR))
            # Compression SDK imports require the selected native environment.
            # pylint: disable=import-outside-toplevel
            from taco_compress.compression.models import CompressionRule
            from taco_compress.compression.rule_cache import RuleCache
            # pylint: enable=import-outside-toplevel

            cache = RuleCache(cache_path=self._experiment_rules_path())
            for category, raw_rules in json.loads(produced.read_text()).items():
                rules = [CompressionRule(**r) for r in raw_rules]
                if rules:
                    cache.save(category, rules)
        # Retain the original native actor result if export fails.
        # Optional cache cleanup must not replace the actor result.
        # pylint: disable-next=broad-exception-caught
        except Exception as e:  # noqa: BLE001
            # A lost rule pool degrades the next task to seed rules; it must not
            # fail the trial.
            self.logger.warning(
                f"Failed to merge TACO rules into the experiment pool: {e}"
            )
