"""Install the ACM controller and policy payload."""

import os
from pathlib import Path

from harbor.environments.base import BaseEnvironment

from baselines.acm.resources import validate_payload
from harnesses.native.offline_agent import MiniSweAgentOffline
from harnesses.native.policy_agent import REMOTE_CONFIG_DIR, MiniSweAgentOurs


class AcmSmokeAgent(MiniSweAgentOurs):
    """Install the ACM policy payload in the native mini-swe actor."""

    def get_version_command(self) -> str:
        """Return the native actor's installed-version command."""
        return (
            "/opt/harbor-agent-local/bin/python -c 'import minisweagent; "
            'print("mini-swe-agent v" + minisweagent.__version__)\''
        )

    async def install(self, environment: BaseEnvironment) -> None:
        """Upload the offline actor and validated ACM policy payload."""
        payload = validate_payload(Path(os.environ["NATIVE_POLICY_PAYLOAD"]))
        await MiniSweAgentOffline.install(self, environment)
        await environment.upload_dir(payload, REMOTE_CONFIG_DIR)
        # A .pth entry keeps the payload importable when task setup replaces
        # PYTHONPATH.
        await environment.upload_dir(payload, "/opt/harbor-acm-payload")
        result = await self.exec_as_root(
            environment,
            command=(
                '/opt/harbor-agent-local/bin/python -c "import site; from '
                "pathlib import Path; Path(site.getsitepackages()[0], "
                "'harbor_acm_payload.pth').write_text('/opt/harbor-acm-payl"
                "oad\\n')\" && /opt/harbor-agent-local/bin/python -c "
                "'import harbor_acm, harbor_hooked_agent; "
                "print(harbor_acm.__file__)'"
            ),
            timeout_sec=60,
        )
        if result.return_code:
            raise RuntimeError(
                "ACM controller payload import probe failed: "
                + str(result.stderr)[-2000:]
            )
