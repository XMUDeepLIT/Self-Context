"""Bridge one completed native SPELL response to its synchronous host reader.

Harbor collects /logs/agent only after run() exits. The original actor reads its
host response inside run(), so this trial-owned view transfers that one real
file
before returning from exec. Dispatch, command ownership and cancellation remain
on the original environment; no response or usage is manufactured here.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from harnesses.native.spell_retention import owned_command


class SpellResponseSyncError(RuntimeError):
    """Missing or invalid native response with unknown usage."""


class SpellResponseEnvironment:
    """Synchronize one native SPELL response before the host actor reads it."""

    def __init__(
        self, environment, owner, remote_response: str, local_response: Path
    ):
        """Bind the owned environment and response-file locations."""
        self.environment = environment
        self.owner = owner
        self.remote_response = remote_response
        self.local_response = local_response

    def __getattr__(self, name):
        """Delegate remaining operations to the original environment."""
        return getattr(self.environment, name)

    async def exec(self, command, *args, **kwargs):
        # Fail closed on anything except OriginalSpellTBAgent.run's single exec.
        # The real environment still resolves every env/cwd/user/timeout
        # default.
        """Execute once and download the native response file."""
        owned_command(command)
        result = await self.environment.exec(command, *args, **kwargs)
        # Both vetted Harbor exec implementations convert a terminal SDK
        # CommandExitException to ExecResult. Transport errors/cancellation
        # never
        # reach this point and must not trigger a speculative download.
        self.owner.receipt.update(
            state="command-returned", command_return_code=result.return_code
        )
        self.owner.receipt["response_sync"] = "downloading"
        # The upstream actor exposes persistence through this save hook.
        # pylint: disable-next=protected-access
        self.owner._save()
        self.local_response.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            prefix=".spell-response-",
            suffix=".download",
            dir=self.local_response.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        try:
            try:
                await self.environment.download_file(
                    self.remote_response, temporary
                )
            except Exception as error:
                self.owner.receipt["response_sync"] = (
                    "transfer-failed-availability-unknown"
                )
                # The upstream actor exposes persistence through this save hook.
                # pylint: disable-next=protected-access
                self.owner._save()
                raise SpellResponseSyncError(
                    "Native SPELL response transfer failed after command "
                    "exit; model-call count unknown"
                ) from error
            # Publish exact downloaded bytes, including malformed native output.
            # A cancelled/failed transfer never replaces the host response.
            temporary.replace(self.local_response)
            try:
                response = json.loads(self.local_response.read_bytes())
                if not isinstance(response, dict):
                    # Keep ValueError for the existing schema-validation API.
                    raise ValueError("Native response must be a JSON object")  # noqa: TRY004
            except (ValueError, UnicodeError) as error:
                self.owner.receipt["response_sync"] = (
                    "invalid-native-json-call-count-unknown"
                )
                # The upstream actor exposes persistence through this save hook.
                # pylint: disable-next=protected-access
                self.owner._save()
                raise SpellResponseSyncError(
                    "Native SPELL response is invalid after transfer; "
                    "model-call count unknown"
                ) from error
            self.owner.receipt["response_sync"] = "downloaded-native-bytes"
            # The upstream actor exposes persistence through this save hook.
            # pylint: disable-next=protected-access
            self.owner._save()
        finally:
            temporary.unlink(missing_ok=True)
        return result
