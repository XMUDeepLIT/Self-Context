"""Model context-window discovery and per-endpoint caching."""

from __future__ import annotations

import httpx

from .settings import current_settings
from .turn_helpers import PROXY_LOGGER

_WINDOW = None
_MODEL_WINDOWS: dict[str, int] = {}


def model_context_window() -> int:
    """Return the configured context window or discover `max_model_len` once."""
    runtime = current_settings().runtime
    if runtime.model_window:
        return runtime.model_window
    if _WINDOW is not None:
        return _WINDOW
    base_url = runtime.upstream_url.rstrip("/")
    if base_url not in _MODEL_WINDOWS:
        try:
            response = httpx.get(
                base_url + "/models", timeout=20, trust_env=False
            ).json()
            model = (response.get("data") or [{}])[0]
            _MODEL_WINDOWS[base_url] = int(model.get("max_model_len") or 0)
        # Optional counting, discovery, and trace failures keep their fallback.
        # pylint: disable-next=broad-exception-caught
        except Exception:  # noqa: BLE001
            PROXY_LOGGER.debug(
                "Model context-window discovery failed", exc_info=True
            )
            _MODEL_WINDOWS[base_url] = 0
    return _MODEL_WINDOWS[base_url]


# pylint: disable-next=invalid-name
_model_window = model_context_window
