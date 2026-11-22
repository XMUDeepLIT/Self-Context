"""Opt-in operator HTTP egress for guest commands, not host control clients."""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Mapping
from urllib.parse import urlsplit


def _valid_host(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return len(host) <= 253 and all(
            re.fullmatch(r"(?!-)[A-Za-z0-9_\-]{1,63}(?<!-)", label)
            for label in host.rstrip(".").split(".")
        )


def _proxy_url(value: str) -> str:
    # All failures are deliberately value-free, including urlsplit/port errors.
    try:
        parsed = urlsplit(value)
        valid = (
            isinstance(value, str)
            and not any(c.isspace() or ord(c) < 32 for c in value)
            and parsed.scheme in ("http", "https")
            and parsed.hostname
            and _valid_host(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
            and "?" not in value
            and "#" not in value
            and parsed.path in ("", "/")
            and (parsed.port is None or 1 <= parsed.port <= 65535)
        )
    except (ValueError, TypeError, AttributeError):
        valid = False
    if not valid:
        raise ValueError(
            "AGENTENV_EGRESS_PROXY requires a credential-free http(s) "
            "proxy root URL"
        ) from None
    return value


def command_egress_env(
    env: Mapping[str, str] | None,
    operator: Mapping[str, str] | None = None,
) -> Mapping[str, str] | None:
    """Merge enabled egress settings into a fresh mapping.

    Explicit command values win, including empty strings. A supplied case alias
    also supplies its missing counterpart, avoiding contradictory defaults in
    clients that prefer lowercase versus uppercase variables.
    """
    operator = os.environ if operator is None else operator
    proxy = operator.get("AGENTENV_EGRESS_PROXY")
    if not proxy:
        return env
    proxy = _proxy_url(proxy)
    if "AGENTENV_EGRESS_NO_PROXY" in operator:
        no_proxy = operator["AGENTENV_EGRESS_NO_PROXY"]
        if not isinstance(no_proxy, str) or any(
            ord(c) < 32 or ord(c) == 127 for c in no_proxy
        ):
            raise ValueError(
                "AGENTENV_EGRESS_NO_PROXY must be a single-line bypass list"
            ) from None
    else:
        bypass = ["localhost", "127.0.0.1", "::1"]
        host = operator.get("NATIVE_ADVERTISE_HOST")
        if host:
            host = host.removeprefix("[").removesuffix("]")
            if not _valid_host(host):
                raise ValueError(
                    "NATIVE_ADVERTISE_HOST must be a hostname or IP address"
                ) from None
            if host not in bypass:
                bypass.append(host)
        no_proxy = ",".join(bypass)
    defaults = {
        "HTTP_PROXY": proxy,
        "http_proxy": proxy,
        "HTTPS_PROXY": proxy,
        "https_proxy": proxy,
        "NO_PROXY": no_proxy,
        "no_proxy": no_proxy,
        # Empty values override stale image SOCKS/all-proxy settings even when
        # template cleanup is disabled. Explicit command overrides still win.
        "ALL_PROXY": "",
        "all_proxy": "",
    }
    supplied = {} if env is None else env
    for upper, lower in (
        ("HTTP_PROXY", "http_proxy"),
        ("HTTPS_PROXY", "https_proxy"),
        ("NO_PROXY", "no_proxy"),
        ("ALL_PROXY", "all_proxy"),
    ):
        if upper in supplied or lower in supplied:
            value = supplied[upper] if upper in supplied else supplied[lower]
            defaults[upper] = defaults[lower] = value
    return defaults | dict(supplied)
