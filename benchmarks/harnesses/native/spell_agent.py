"""Native SPELL with run-owned I/O retention; the pinned actor is unmodified."""

from __future__ import annotations

import asyncio
from pathlib import Path, PurePosixPath

from harbor.models.trial.paths import EnvironmentPaths

from baselines.spell.spell_tb_agent import SpellTBAgent as OriginalSpellTBAgent
from harnesses.native.spell_response import SpellResponseEnvironment
from harnesses.native.spell_retention import (
    REMOTE_IO,
    SpellCommandOwner,
    finish_cancel,
)


class SpellTBAgent(OriginalSpellTBAgent):
    """Keep SPELL's original actor with trial-owned command and response I/O."""

    async def install(self, environment):
        """Install the actor and its command-retention helpers."""
        await super().install(environment)
        await self.exec_as_root(environment, command=f"mkdir -p {REMOTE_IO}")
        source = Path(__file__).with_name("spell_io")
        for name in ("launch.sh", "retention.clj"):
            await environment.upload_file(source / name, f"{REMOTE_IO}/{name}")
        await self.exec_as_root(
            environment, command=f"chmod -R a+rX {REMOTE_IO}"
        )

    async def run(self, instruction, environment, context):
        """Run SPELL and synchronize its actual response file."""
        with SpellCommandOwner(environment, self.logs_dir) as owner:
            try:
                # Original request, prompt, sampling, budgets, profile and run
                # method.
                response_environment = SpellResponseEnvironment(
                    environment,
                    owner,
                    str(PurePosixPath(EnvironmentPaths.agent_dir) / self._RESP),
                    self.logs_dir / self._RESP,
                )
                await super().run(instruction, response_environment, context)
            except asyncio.CancelledError:
                await finish_cancel(owner)
                raise
            else:
                owner.receipt["state"] = "returned"
                # Persist the patched upstream actor through its existing save
                # hook.
                # pylint: disable-next=protected-access
                owner._save()

    def populate_context_post_run(self, context):
        """Publish actual native SPELL usage or retain its unknown status."""
        super().populate_context_post_run(context)
        response = self._read_response()
        total = ((response or {}).get("usage") or {}).get("total")
        metadata = dict(context.metadata or {})
        metadata["recording_overlay"] = (
            "harnesses.native.spell_agent:SpellTBAgent"
        )
        metadata["n_lm_calls"] = total.get("calls") if total else None
        metadata["native_usage_summary_available"] = bool(total)
        metadata["native_cost_verified"] = False
        # Native local $0 is not a verified price, and absent final usage is
        # unknown.
        context.cost_usd = None
        if not total:
            context.n_input_tokens = None
            context.n_cache_tokens = None
            context.n_output_tokens = None
        context.metadata = metadata
