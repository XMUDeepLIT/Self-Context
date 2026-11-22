"""Validate service URLs and separate actor credentials."""

from __future__ import annotations

import ipaddress
import os
import secrets
from collections.abc import Mapping
from urllib.parse import urlsplit

from .. import runner
from ..network import Listener


def local_listener(listener: Listener) -> bool:
    """Check whether a listener is restricted to the local machine."""
    try:
        return ipaddress.ip_address(listener.bind_host).is_loopback
    except ValueError:
        return listener.bind_host.lower() == "localhost"


def actor_key(provider_key: str = "") -> str:
    """Create an actor credential distinct from the provider key."""
    key = os.environ.get("GATEWAY_API_KEY", "")
    if (
        key
        and provider_key not in {"", "EMPTY"}
        and secrets.compare_digest(key.encode(), provider_key.encode())
    ):
        raise runner.RunConfigurationError(
            "Sandbox ingress and upstream provider credentials must differ"
        )
    return key or "EMPTY"


def authorized(headers: Mapping[str, str], listener: Listener) -> bool:
    """Compare actor-facing listener credentials in constant time."""
    expected = os.environ.get("GATEWAY_API_KEY", "")
    if not expected or local_listener(listener):
        return True
    scheme, _, value = headers.get("authorization", "").partition(" ")
    supplied = (
        value if scheme.lower() == "bearer" else headers.get("x-api-key", "")
    )
    return secrets.compare_digest(supplied.encode(), expected.encode())


def validate_url(value: str, name: str) -> None:
    """Require an HTTP(S) API base without embedded credentials."""
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise runner.RunConfigurationError(
            f"{name} must be an HTTP(S) URL without credentials or query "
            f"strings"
        )
