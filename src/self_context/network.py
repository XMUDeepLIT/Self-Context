"""Separate host-local listeners from addresses reachable by sandbox clients."""

from dataclasses import dataclass
from ipaddress import ip_address
from urllib.parse import urlsplit


def validate_advertised_host(host: str) -> str:
    """Require a routable hostname or IP for sandbox ingress."""
    if not host or any(character in host for character in "/@?#"):
        raise ValueError(
            "NATIVE_ADVERTISE_HOST must be a hostname or IP address"
        )
    host = host.removeprefix("[").removesuffix("]")
    try:
        address = ip_address(host)
    except ValueError:
        if ":" in host or host.lower().rstrip(".") in {
            "localhost",
            "localhost.localdomain",
        }:
            raise ValueError(
                "Sandbox clients need a non-loopback advertised host"
            ) from None
        if not all(
            part and all(c.isalnum() or c == "-" for c in part)
            for part in host.rstrip(".").split(".")
        ):
            raise ValueError("Invalid advertised hostname") from None
    else:
        if address.is_loopback or address.is_unspecified:
            raise ValueError(
                "Sandbox clients cannot reach a loopback or wildcard address"
            )
    return host


def _authority(host: str, port: int) -> str:
    """Format an IPv4, IPv6, or hostname authority with its port."""
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


@dataclass(frozen=True)
class Listener:
    """Bind, local-probe, and sandbox-advertised addresses for one service."""

    port: int
    bind_host: str = "127.0.0.1"
    advertised_host: str | None = None

    def __post_init__(self):
        """Reject invalid listener ports and advertised API addresses."""
        if not 1 <= self.port <= 65535:
            raise ValueError("Listener port must be between 1 and 65535")
        if self.advertised_host is not None:
            validate_advertised_host(self.advertised_host)
            if self.bind_host in {"127.0.0.1", "localhost", "::1"}:
                raise ValueError(
                    "A sandbox-facing listener must not bind only to loopback"
                )

    @classmethod
    def for_sandbox(cls, port: int, advertised_host: str) -> "Listener":
        """Construct a listener with an explicit sandbox-reachable address."""
        host = validate_advertised_host(advertised_host)
        return cls(port, "::" if ":" in host else "0.0.0.0", host)

    @property
    def probe_base_url(self) -> str:
        """Return a local HTTP address suitable for readiness checks."""
        host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(
            self.bind_host, self.bind_host
        )
        return "http://" + _authority(host, self.port)

    @property
    def local_api_url(self) -> str:
        """Return the loopback API base for local actors."""
        return self.probe_base_url + "/v1"

    @property
    def public_api_url(self) -> str:
        """Return the API base reachable from the actor's environment."""
        if self.advertised_host is None:
            raise ValueError(
                "This listener has no sandbox-facing advertised address"
            )
        return "http://" + _authority(self.advertised_host, self.port) + "/v1"


def validate_sandbox_url(value: str, expected_port: int | None = None) -> None:
    """Reject API URLs that cannot be used by remote sandboxes."""
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "Sandbox endpoint must be an HTTP(S) API URL without credentials"
        )
    validate_advertised_host(parsed.hostname)
    if expected_port is not None and parsed.port != expected_port:
        raise ValueError("Advertised port differs from the run-owned listener")
