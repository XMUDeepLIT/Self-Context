"""Real socket handoff regressions, with no provider or sandbox traffic."""

import errno
import os
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import httpx
import pytest

from self_context.execution import processes
from self_context.execution.listeners import ServerSet, child_socket


def test_specific_address_collision_is_rejected():
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.2", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        # The original allocator falsely regarded this port as available.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
        with ServerSet() as servers:
            with pytest.raises(OSError) as error:
                servers.reserve("0.0.0.0", port)
            assert error.value.errno == errno.EADDRINUSE
            selected = servers.reserve("0.0.0.0")
            assert selected != port


def test_reservation_lasts_until_cleanup():
    with ServerSet() as servers:
        port = servers.reserve("0.0.0.0")
        with socket.socket() as competitor, pytest.raises(OSError):
            competitor.bind(("127.0.0.1", port))
        env, fds = child_socket(servers.environment(dict(os.environ)), port)
        assert len(fds) == 1
        assert env["SELF_CONTEXT_LISTENER_FD"] == str(fds[0])
        actor_env, actor_fds = child_socket(
            servers.environment(dict(os.environ)), 0
        )
        assert not actor_fds
        assert "SELF_CONTEXT_LISTENER_FDS" not in actor_env
    with socket.socket() as after:
        after.bind(("0.0.0.0", port))


def test_parallel_real_forward_servers_keep_reserved_sockets(tmp_path):
    with ServerSet() as servers:
        ports = [servers.reserve("0.0.0.0") for _ in range(9)]
        assert len(set(ports)) == 9
        env = servers.environment(dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        with ExitStack() as stack:
            lock = threading.Lock()

            def start(index):
                output = tmp_path / str(index)
                output.mkdir()
                port = ports[index]
                command = [
                    sys.executable,
                    "-B",
                    "-m",
                    "self_context.launch",
                    "forward-server",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    str(port),
                    "--upstream",
                    "http://127.0.0.1:1/v1",
                    "--trace-full",
                    str(output / "wire.jsonl"),
                ]
                context = processes.service(
                    command, env, output, port, "transport"
                )
                context.__enter__()
                with lock:
                    stack.callback(context.__exit__, None, None, None)

            with ThreadPoolExecutor(max_workers=9) as pool:
                list(pool.map(start, range(9)))
            with httpx.Client(trust_env=False) as client:
                for port in ports:
                    assert (
                        client.get(
                            f"http://127.0.0.1:{port}/health"
                        ).status_code
                        == 200
                    )
            assert not list(
                tmp_path.rglob("wire.jsonl")
            )  # /health never calls upstream


@pytest.mark.parametrize("role", ["policy", "proxy"])
def test_real_policy_and_proxy_inherit_socket_without_model_calls(
    tmp_path, role
):
    from self_context import runner

    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with ServerSet() as servers:
        port = servers.reserve("0.0.0.0")
        env = servers.environment(env)
        if role == "proxy":
            env["SELF_CONTEXT_PROXY_BIND"] = "0.0.0.0"
            context = runner.start_proxy(env, port, tmp_path)
        else:
            source = tmp_path / "native_fixture.py"
            # Policy source import is real, but /health creates no sessions.
            source.write_text("raise_if_used = True\n")
            command = [
                sys.executable,
                "-B",
                "-m",
                "self_context.launch",
                "policy-server",
                "--source",
                str(source),
                "--benchmark",
                "tb21",
                "--method",
                "folding",
                "--output",
                str(tmp_path / "policy"),
                "--host",
                "0.0.0.0",
                "--port",
                str(port),
            ]
            context = processes.service(command, env, tmp_path, port, role)
        with context:
            with httpx.Client(trust_env=False) as client:
                assert (
                    client.get(f"http://127.0.0.1:{port}/health").status_code
                    == 200
                )
            with socket.socket() as competitor, pytest.raises(OSError):
                competitor.bind(("0.0.0.0", port))
    assert not list(tmp_path.rglob("*.jsonl"))
