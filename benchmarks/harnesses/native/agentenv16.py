"""AgentENV transport for CLM Harbor 0.16.1 interface.

The actor remains clm_harness.clm_agent.harness:ClmAgent. Only sandbox transport
changes. Harbor 0.16.1 lacks the 0.20 startup-env helper, so creation is
explicit.
"""

from harnesses.native.agentenv import AgentEnvEnvironment


class ClmAgentEnv(AgentEnvEnvironment):
    # Harbor16 exposes the same per-command dispatch seam as Harbor20. Inherit
    # the optional egress merge and template cleanup; never patch vendor
    # classes.
    """Adapt explicit AgentENV templates to Harbor 0.16.1."""

    async def _create_sandbox(self):
        # Use the SDK types installed in this Harbor-version environment.
        # pylint: disable=import-outside-toplevel
        from e2b import AsyncSandbox
        from harbor.models.task.config import NetworkMode
        # pylint: enable=import-outside-toplevel

        self._sandbox = await AsyncSandbox.create(
            template=self._template_name,
            metadata={
                "environment_name": self.environment_name,
                "session_id": self.session_id,
                "owner": self._owner,
            },
            timeout=86400,
            allow_internet_access=self.network_policy.network_mode
            != NetworkMode.NO_NETWORK,
            network=self._sandbox_create_network_options(),
        )
