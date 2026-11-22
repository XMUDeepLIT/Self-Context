"""Install the vendored mini-swe-agent 2.4.6 from dataset-provided wheels."""

import os
from pathlib import Path

from harnesses.native import mini_swe_agent as base


class MiniSweAgentOffline(base.MiniSweAgentLocal):
    """Install the original mini-swe actor from prepared offline wheels."""

    @staticmethod
    def name():
        """Return Harbor's offline mini-swe actor identifier."""
        return "mini-swe-agent-offline"

    def get_version_command(self):
        """Return the installed mini-swe version-check command."""
        return (
            "/opt/harbor-agent-local/bin/python -c 'import minisweagent; "
            "print(minisweagent.__version__)'"
        )

    async def install(self, environment):
        # Install offline wheels and the glibc shim for Alpine images.
        # No online installation or verifier packages enter the actor bundle.
        """Upload and install the prepared offline actor bundle."""
        bundle = Path(os.environ["HARBOR_AGENT_OFFLINE_BUNDLE"])
        if not (bundle / "install.sh").is_file():
            raise FileNotFoundError(bundle)
        await environment.upload_dir(bundle, "/tmp/brx-agent-offline")
        await environment.upload_dir(
            base.LOCAL_MINI_SWE_AGENT_DIR, base.REMOTE_MINI_SWE_AGENT_DIR
        )
        await self.exec_as_root(
            environment,
            command=(
                "chmod +x /tmp/brx-agent-offline/tools/uv; "
                "bash /tmp/brx-agent-offline/install.sh /tmp/brx-agent-offline "
                + base.REMOTE_MINI_SWE_AGENT_DIR
            ),
            timeout_sec=600,
        )
