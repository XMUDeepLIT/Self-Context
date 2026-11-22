"""Explicit resources and native limits for a QwenClawBench actor process."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class QwenClawSettings:
    """Model routing, run identity, and prepared native resource locations."""

    model: str
    provider: str
    policy: str
    run_name: str
    base_url: str
    openclaw_home: Path
    runtime_environment: Path
    template: str
    owner: str
    exact_context_delegate: str = ""
    patch_receipts: Path | None = None
    context_window: int = 131072
    sandbox_timeout: int = 86400
    request_timeout: int = 120
    requested_cpu: int = 4
    requested_memory_mb: int = 8192

    def __post_init__(self) -> None:
        """Validate the native model identity and credential-free API base."""
        if self.model not in ("Qwen3.6-27B", "Qwen3.8-27B"):
            raise ValueError("Supported models: Qwen3.6-27B and Qwen3.8-27B")
        parsed = urlsplit(self.base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "Native model API base must be an HTTP(S) URL without "
                "credentials"
            )

    @classmethod
    def from_environment(cls, environ: Mapping[str, str]) -> QwenClawSettings:
        """Convert the native subprocess environment at its entry boundary.

        Args:
            environ: Explicit native resource paths and run routing inputs.

        Returns:
            Immutable native actor configuration with the original run limits.

        Raises:
            KeyError: If a required launch input is missing.
            ValueError: If the configured model is unsupported.
        """
        receipts = environ.get("NATIVE_PATCH_RECEIPTS")
        return cls(
            model=environ["NATIVE_MODEL"],
            provider=environ["NATIVE_PROVIDER"],
            policy=environ["NATIVE_POLICY"],
            run_name=environ["NATIVE_RUN_NAME"],
            base_url=environ["NATIVE_BASE_URL"],
            openclaw_home=Path(environ["NATIVE_OPENCLAW_HOME"]),
            runtime_environment=Path(environ["NATIVE_OPENCLAW_ENV_FILE"]),
            template=environ["NATIVE_QC_TEMPLATE"],
            owner=environ["AGENTENV_OWNER"],
            exact_context_delegate=environ.get(
                "NATIVE_EXACT_CONTEXT_DELEGATE", ""
            ),
            patch_receipts=Path(receipts) if receipts else None,
        )
