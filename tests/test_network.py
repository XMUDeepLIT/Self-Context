"""Validate public endpoint formatting and hostname resolution."""

import pytest

from self_context.network import (
    Listener,
    validate_advertised_host,
    validate_sandbox_url,
)


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",
        "127.0.1.9",
        "localhost",
        "localhost.",
        "0.0.0.0",
        "::",
        "::1",
    ],
)
def test_guest_cannot_use_host_loopback_or_wildcard(host):
    with pytest.raises(ValueError):
        validate_advertised_host(host)


def test_guest_listener_and_local_probe_are_distinct():
    listener = Listener.for_sandbox(12001, "192.0.2.12")
    assert listener.bind_host == "0.0.0.0"
    assert listener.local_api_url == "http://127.0.0.1:12001/v1"
    assert listener.public_api_url == "http://192.0.2.12:12001/v1"


def test_ipv6_address_formatting():
    listener = Listener.for_sandbox(12001, "2001:db8::12")
    assert listener.public_api_url == "http://[2001:db8::12]:12001/v1"
    assert listener.local_api_url == "http://[::1]:12001/v1"


def test_no_advertisement_for_a_loopback_listener():
    with pytest.raises(ValueError):
        Listener(12001, advertised_host="192.0.2.12")


def test_no_silent_port_mismatch():
    with pytest.raises(ValueError, match="port"):
        validate_sandbox_url("http://192.0.2.12:12001/v1", expected_port=12002)
