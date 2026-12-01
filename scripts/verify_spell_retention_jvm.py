"""Run five isolated SPELL JVM diagnostics against a loopback mock provider."""

from __future__ import annotations

import argparse
import http.server
import json
import os
import signal
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any


class Scenario(StrEnum):
    """Work boundaries exercised by the diagnostic."""

    CONTROL = "control"
    SUCCESS = "success"
    PENDING = "pending"
    TOOL_PENDING = "tool-pending"
    HARDKILL = "hardkill"

    @property
    def completes(self) -> bool:
        """Whether the JVM should finish without cancellation."""
        return self in {self.CONTROL, self.SUCCESS}

    @property
    def provider_pending(self) -> bool:
        """Whether the mock should withhold its response."""
        return self in {self.PENDING, self.HARDKILL}


@dataclass(frozen=True)
class DiagnosticConfig:
    """Explicit runtime, receipt location, hook, and bounded wait times."""

    runtime: Path
    output: Path
    hook: Path = (
        Path(__file__).resolve().parents[1]
        / "benchmarks/harnesses/native/spell_io/retention.clj"
    )
    work_timeout: float = 30
    shutdown_timeout: float = 10

    def validate(self) -> None:
        """Reject unusable inputs before creating receipts or processes."""
        required = (
            self.runtime / "jre/bin/java",
            self.runtime / "config/agent-profiles/io-tc.agent.edn",
            self.runtime / "classes",
            self.runtime / "lib",
            self.hook,
        )
        for path in required:
            if not path.exists():
                raise ValueError(f"Missing runtime/hook path: {path}")
        if not os.access(self.runtime / "jre/bin/java", os.X_OK):
            raise ValueError("Runtime jre/bin/java is not executable")
        if self.output.exists():
            raise ValueError(f"Choose a new output directory: {self.output}")
        if self.work_timeout <= 0 or self.shutdown_timeout <= 0:
            raise ValueError("Diagnostic timeouts must be positive")


@dataclass(frozen=True)
class DiagnosticResult:
    """Operational receipt for one isolated scenario."""

    fixture: str
    returncode: int
    log: str
    type: str = "isolated-JVM-loopback-mock-NOT-actor-benchmark"
    actual_gpu_calls: int = 0


@dataclass(frozen=True)
class ChildProcess:
    """A descendant PID with Linux start time to guard against PID reuse."""

    pid: int
    started: str

    def running(self) -> bool:
        """Return whether the same process still exists and is not a zombie."""
        state = process_state(self.pid)
        return (
            state is not None and state[0] != "Z" and state[1] == self.started
        )


def process_state(pid: int) -> tuple[str, str] | None:
    """Read state and start time without misparsing spaces in process names."""
    try:
        fields = (
            Path(f"/proc/{pid}/stat")
            .read_text(encoding="utf-8")
            .rsplit(")", 1)[1]
            .split()
        )
        return fields[0], fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def owned_descendants(pid: int) -> list[ChildProcess]:
    """Snapshot descendants of a JVM launched by this diagnostic."""
    descendants: dict[int, ChildProcess] = {}
    pending = [pid]
    while pending:
        parent = pending.pop()
        for path in Path(f"/proc/{parent}/task").glob("*/children"):
            try:
                children = [int(value) for value in path.read_text().split()]
            except FileNotFoundError:
                continue
            for child in children:
                state = process_state(child)
                if child not in descendants and state is not None:
                    descendants[child] = ChildProcess(child, state[1])
                    pending.append(child)
    return list(descendants.values())


def cleanup_process(
    process: subprocess.Popen, children: list[ChildProcess], timeout: float
) -> None:
    """Reap the owned JVM and stop only its identity-checked descendants."""
    try:
        if process.poll() is None:
            children.extend(owned_descendants(process.pid))
            process.kill()
        process.wait(timeout=timeout)
    finally:
        for child in children:
            if child.running():
                try:
                    os.kill(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


@dataclass
class MockProvider:
    """Per-scenario mock state; never shared with another scenario."""

    scenario: Scenario
    request_path: Path
    stopped: threading.Event

    def handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        """Create a request handler bound to this provider's state."""
        provider = self

        class Handler(http.server.BaseHTTPRequestHandler):
            """Serve one local synthetic SPELL completion."""

            def log_message(self, format: str, *args: Any) -> None:
                """Suppress the default HTTP access log."""

            def do_POST(self) -> None:  # pylint: disable=invalid-name
                """Record the real request and optionally hold the reply."""
                body = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                write_json(provider.request_path, body)
                if provider.scenario.provider_pending:
                    provider.stopped.wait()
                    return
                suffix = (
                    '\'(io/sh "printf native-tool-ok")'
                    if provider.scenario.completes
                    else '\'(io/sh "sleep 30")'
                )
                payload = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "tool_calls": [
                                        {
                                            "function": {
                                                "name": "spell_suffix",
                                                "arguments": json.dumps(
                                                    {"suffix": suffix}
                                                ),
                                            }
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 17,
                            "completion_tokens": 8,
                            "total_tokens": 25,
                        },
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        return Handler


@contextmanager
def loopback_provider(scenario: Scenario, request_path: Path) -> Iterator[str]:
    """Own the loopback server, worker threads, and pending-request release."""
    provider = MockProvider(scenario, request_path, threading.Event())
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), provider.handler()
    )
    server.daemon_threads = False
    thread = threading.Thread(target=server.serve_forever)
    try:
        thread.start()
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        provider.stopped.set()
        server.shutdown()
        server.server_close()
        thread.join()


def write_json(path: Path, value: Any) -> None:
    """Write a diagnostic artifact as readable JSON."""
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def build_request(config: DiagnosticConfig, folder: Path) -> dict[str, Any]:
    """Build the unchanged isolated SPELL request."""
    return {
        "mode": "spell",
        "model": "openai-chat-tc:isolated-mock",
        "agent_profile": str(
            config.runtime / "config/agent-profiles/io-tc.agent.edn"
        ),
        "prompt": "Isolated fixture. Return one expression.",
        "depth": 100,
        "budget": 0,
        "trace": True,
        "trace_dir": str(folder / "spell-trace"),
        "retries": [],
    }


def build_command(
    config: DiagnosticConfig, scenario: Scenario, folder: Path
) -> list[str]:
    """Construct a JVM command, omitting the hook only for the control."""
    classpath = os.pathsep.join(
        str(config.runtime / part)
        for part in ("classes", "src", "resources", "config/spl-lib", "lib/*")
    )
    command = [
        str(config.runtime / "jre/bin/java"),
        "-Xmx1g",
        "-XX:+UseSerialGC",
        "-XX:TieredStopAtLevel=1",
        "-Xss8m",
        "-cp",
        classpath,
        "clojure.main",
    ]
    if scenario != Scenario.CONTROL:
        command.extend(["-i", str(config.hook)])
    return command + [
        "-m",
        "spell.benchmark-api",
        "--request",
        str(folder / "request.json"),
        "--response",
        str(folder / "response.json"),
    ]


def require(condition: bool, message: str, folder: Path) -> None:
    """Report an operational failure with its diagnostic artifact location."""
    if not condition:
        raise RuntimeError(f"{message}; inspect {folder}")


def wait_for_boundary(
    process: subprocess.Popen,
    scenario: Scenario,
    folder: Path,
    timeout: float,
    observed_children: list[ChildProcess] | None = None,
) -> list[ChildProcess]:
    """Wait for work and preserve observed ownership even if startup fails."""
    expected = (
        ':name "io/sh"' if not scenario.provider_pending else ":kind :model"
    )
    journal = folder / "spell-retention/events.ednlog"
    request_path = folder.parent / f"{scenario}-actual-http-request.json"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        children = owned_descendants(process.pid)
        if observed_children is not None:
            for child in children:
                if child not in observed_children:
                    observed_children.append(child)
        boundary_visible = (
            scenario.provider_pending and request_path.exists()
        ) or (not scenario.provider_pending and bool(children))
        if (
            journal.exists()
            and expected in journal.read_text()
            and boundary_visible
        ):
            return (
                observed_children if observed_children is not None else children
            )
        require(
            process.poll() is None, "JVM exited before work boundary", folder
        )
        time.sleep(0.02)
    raise RuntimeError(
        f"Timed out waiting for {scenario} work; inspect {folder}"
    )


def check_artifacts(scenario: Scenario, folder: Path) -> None:
    """Check native outputs and cancellation behavior."""
    response = folder / "response.json"
    journal_path = folder / "spell-retention/events.ednlog"
    trace = folder / "spell-trace/trace.edn"
    if scenario.completes:
        require(response.is_file(), "Native response missing", folder)
        data = json.loads(response.read_text())
        require(
            data.get("ok") is True, "Native response reports failure", folder
        )
        require(
            data.get("usage", {}).get("total", {}).get("calls") == 1,
            "Expected exactly one mock provider call",
            folder,
        )
        require(trace.is_file(), "Native trace missing", folder)
        if scenario == Scenario.CONTROL:
            require(
                not journal_path.exists(),
                "Control unexpectedly retained events",
                folder,
            )
            return
        journal = journal_path.read_text() if journal_path.exists() else ""
        for marker in (":kind :model", ":kind :tool", "native-tool-ok"):
            require(
                marker in journal, f"Retention journal missing {marker}", folder
            )
        return
    journal = journal_path.read_text() if journal_path.exists() else ""
    require(
        ":event :trace-checkpoint" in journal,
        "Trace checkpoint event missing",
        folder,
    )
    require(
        not response.exists(), "Cancellation produced a final response", folder
    )
    require(
        (folder / "spell-retention/trace-checkpoint.edn").is_file(),
        "Durable trace checkpoint missing",
        folder,
    )
    if scenario == Scenario.HARDKILL:
        require(
            not trace.exists(),
            "Hard kill unexpectedly exported native trace",
            folder,
        )
    else:
        require(
            ":event :jvm-shutdown" in journal,
            "Shutdown hook did not run",
            folder,
        )
        require(trace.is_file(), "Native shutdown export missing", folder)
    if scenario.provider_pending:
        require(
            ":event :provider-usage-checkpoint" not in journal,
            "Pending provider usage was finalized without a response",
            folder,
        )


def run_scenario(
    config: DiagnosticConfig, scenario: Scenario
) -> DiagnosticResult:
    """Run one JVM and always clean up its server and owned processes."""
    folder = config.output / f"jvm-{scenario}"
    folder.mkdir()
    request_path = config.output / f"{scenario}-actual-http-request.json"
    write_json(folder / "request.json", build_request(config, folder))
    children: list[ChildProcess] = []
    with loopback_provider(scenario, request_path) as base_url:
        env = dict(
            os.environ,
            SPELL_CHAT_BASE_URL=base_url,
            SPELL_CHAT_API_KEY="mock-only",
            SPELL_RETENTION_DIR=str(folder / "spell-retention"),
        )
        with (folder / "output.txt").open("w") as logs:
            # The finally block also owns descendants; Popen.__exit__ does not.
            process = subprocess.Popen(  # pylint: disable=consider-using-with
                build_command(config, scenario, folder),
                cwd=folder,
                env=env,
                stdout=logs,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                (folder / "owned-jvm.pid").write_text(str(process.pid))
                if scenario.completes:
                    process.wait(timeout=config.work_timeout)
                    require(
                        process.returncode == 0,
                        "JVM exited unsuccessfully",
                        folder,
                    )
                else:
                    children = wait_for_boundary(
                        process,
                        scenario,
                        folder,
                        config.work_timeout,
                        children,
                    )
                    if scenario == Scenario.TOOL_PENDING:
                        write_json(
                            folder / "actual-tool-child-pids.json",
                            [c.pid for c in children],
                        )
                    process.send_signal(signal.SIGSTOP)
                    (folder / "spell-retention.stop").write_text("cancelled\n")
                    if scenario == Scenario.HARDKILL:
                        process.kill()
                    else:
                        process.terminate()
                        process.send_signal(signal.SIGCONT)
                    process.wait(timeout=config.shutdown_timeout)
                    deadline = time.monotonic() + 3
                    while (
                        any(c.running() for c in children)
                        and time.monotonic() < deadline
                    ):
                        time.sleep(0.01)
                    require(
                        not any(c.running() for c in children),
                        "Owned tool child still running after shutdown",
                        folder,
                    )
                check_artifacts(scenario, folder)
                return DiagnosticResult(
                    str(scenario), process.returncode, str(folder)
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"JVM timed out; inspect {folder / "output.txt"}"
                ) from exc
            finally:
                cleanup_process(process, children, config.shutdown_timeout)


def compare_control(output: Path) -> None:
    """Check request/response parity with retention enabled."""
    control = json.loads((output / "jvm-control/response.json").read_text())
    success = json.loads((output / "jvm-success/response.json").read_text())
    for key in ("ok", "mode", "usage", "result"):
        require(
            key in control and key in success and control[key] == success[key],
            f"Retention instrumentation changed response field {key}",
            output,
        )
    control_request = json.loads(
        (output / "control-actual-http-request.json").read_text()
    )
    success_request = json.loads(
        (output / "success-actual-http-request.json").read_text()
    )
    require(
        control_request == success_request,
        "Retention instrumentation changed the provider request",
        output,
    )


def run_diagnostics(config: DiagnosticConfig) -> list[DiagnosticResult]:
    """Run all five scenarios using an explicitly supplied local runtime."""
    config.validate()
    config.output.mkdir(parents=True, exist_ok=False)
    results = [run_scenario(config, scenario) for scenario in Scenario]
    compare_control(config.output)
    write_json(config.output / "jvm-receipt.json", [asdict(r) for r in results])
    return results


def main(argv: list[str] | None = None) -> int:
    """Parse explicit paths and run the local JVM diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime",
        type=Path,
        required=True,
        help="Existing compiled SPELL runtime; read-only",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New private receipt directory",
    )
    args = parser.parse_args(argv)
    config = DiagnosticConfig(args.runtime.resolve(), args.output.resolve())
    results = run_diagnostics(config)
    print(json.dumps([asdict(result) for result in results], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
