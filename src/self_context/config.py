"""Site configuration kept separate from experiment settings."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from .resources import resource_root, writable_root


@dataclass(frozen=True)
class Site:
    """Local resource locations and independent model and judge endpoints."""

    root: Path
    model_base_url: str
    model_dir: Path
    data_dir: Path
    output_dir: Path
    api_key: str = field(default="EMPTY", repr=False)
    judge_base_url: str = ""
    judge_model: str = "Qwen3.8-27B"

    @property
    def benchmarks_dir(self) -> Path:
        """Return the root directory for harnesses, baselines, and configs."""
        return self.root / "benchmarks"

    @property
    def baselines_dir(self) -> Path:
        """Return the bundled comparison baselines directory."""
        return self.benchmarks_dir / "baselines"

    @property
    def configs_dir(self) -> Path:
        """Return the bundled benchmark configurations directory."""
        return self.benchmarks_dir / "configs"

    @property
    def harnesses_dir(self) -> Path:
        """Return the bundled native benchmark harnesses directory."""
        return self.benchmarks_dir / "harnesses"

    @property
    def vendor_dir(self) -> Path:
        """Return the vendored benchmark helper directory."""
        return self.benchmarks_dir / "vendor"

    @classmethod
    def from_environment(
        cls,
        root: Path | None = None,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> "Site":
        """Read site paths and credential-free API base URLs.

        Args:
            root: Optional explicit release resource directory.
            environ: Launch inputs; defaults to the process environment.

        Returns:
            Immutable locations, credentials, and model and judge endpoints.

        Raises:
            ValueError: If an API base contains credentials or endpoint
                suffixes.
        """
        environ = os.environ if environ is None else environ
        root = resource_root(root, environ=environ)
        work = writable_root(root)
        base = environ.get("MODEL_BASE_URL", "http://127.0.0.1:8000/v1").rstrip(
            "/"
        )
        judge_base = environ.get("JUDGE_BASE_URL", base).rstrip("/")
        for name, value in (
            ("MODEL_BASE_URL", base),
            ("JUDGE_BASE_URL", judge_base),
        ):
            parsed = urlsplit(value)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError(f"{name} must be an HTTP(S) API base URL")
            if (
                parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError(
                    "Pass API credentials through environment variables, "
                    "not URLs"
                )
            if parsed.path.endswith(
                ("/chat/completions", "/responses", "/messages")
            ):
                raise ValueError(
                    f"{name} must be the API base, not a completion endpoint"
                )
        return cls(
            root,
            base,
            Path(environ.get("MODEL_DIR", str(work / "models"))).resolve(),
            Path(environ.get("DATA_DIR", str(work / "data"))).resolve(),
            Path(environ.get("OUTPUT_DIR", str(work / "outputs"))).resolve(),
            environ.get("MODEL_API_KEY", "EMPTY"),
            judge_base,
            environ.get("JUDGE_MODEL", "Qwen3.8-27B"),
        )
