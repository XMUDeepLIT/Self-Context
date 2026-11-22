"""Own child processes, readiness probes, logs, and reverse-order cleanup."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .. import runner
from ..network import Listener
from . import judge_transport, listeners
from .model import Command


@contextmanager
def service(
    command: list[str],
    env: dict[str, str],
    output: Path,
    port: int,
    role: str = "policy",
) -> Iterator[None]:
    """Own a service, its readiness probe, and startup diagnostics."""
    # Readiness probing needs HTTPX; process planning does not.
    # pylint: disable-next=import-outside-toplevel
    import httpx

    listener = Listener(
        port,
        command[command.index("--host") + 1]
        if "--host" in command
        else "127.0.0.1",
    )
    log_path = output / (role + ".log")

    def diagnostic(message):
        """Read a bounded process-log tail for a launch error."""
        log.flush()
        return (
            f"{role} {message}; {log_path}:\n"
            + log_path.read_text(errors="replace")[-12000:]
        )

    with log_path.open("x") as log:
        child_env, fds = listeners.child_socket(env, port)
        process = subprocess.Popen(
            command,
            cwd=output,
            env=child_env,
            pass_fds=fds,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            with httpx.Client(trust_env=False, timeout=2) as client:
                for _ in range(120):
                    if process.poll() is not None:
                        raise RuntimeError(
                            diagnostic(
                                f"exited with status {process.returncode}"
                            )
                        )
                    try:
                        if (
                            client.get(
                                listener.probe_base_url + "/health"
                            ).status_code
                            == 200
                        ):
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(1)
                else:
                    raise TimeoutError(diagnostic("readiness timed out"))
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def execute(
    entries: list[Command],
    env: dict[str, str],
    output: Path,
    listener: Listener,
    gate_listener: Listener,
) -> None:
    """Run a child with an explicit environment and output log."""
    with ExitStack() as stack:
        for entry in entries:
            role = entry["role"]
            if role == "judge":
                stack.enter_context(
                    service(
                        entry["argv"],
                        judge_transport.service_environment(env),
                        output,
                        int(entry["argv"][entry["argv"].index("--port") + 1]),
                        role,
                    )
                )
            elif role == "proxy":
                stack.enter_context(
                    runner.start_proxy(env, listener.port, output)
                )
            elif role in {"gate", "policy", "transport"}:
                stack.enter_context(
                    service(
                        entry["argv"],
                        env,
                        output,
                        gate_listener.port if role == "gate" else listener.port,
                        role,
                    )
                )
            else:
                with (output / (role + ".log")).open("x") as log:
                    subprocess.run(
                        entry["argv"],
                        cwd=output,
                        env=listeners.child_socket(env, 0)[0],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
