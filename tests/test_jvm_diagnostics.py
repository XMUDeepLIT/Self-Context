"""Regression coverage for the isolated JVM diagnostic, without a JVM dependency."""

import importlib.util
import json
import signal
import sys
import threading
from pathlib import Path
from unittest.mock import Mock
from urllib.request import Request, urlopen

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/verify_spell_retention_jvm.py"
)
SPEC = importlib.util.spec_from_file_location(
    "jvm_diagnostic_test_module", SCRIPT
)
diag = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = diag
SPEC.loader.exec_module(diag)


@pytest.fixture
def config(tmp_path):
    runtime = tmp_path / "runtime"
    for name in ("classes", "lib", "config/agent-profiles"):
        (runtime / name).mkdir(parents=True)
    java = runtime / "jre/bin/java"
    java.parent.mkdir(parents=True)
    java.touch(mode=0o700)
    (runtime / "config/agent-profiles/io-tc.agent.edn").touch()
    hook = tmp_path / "retention.clj"
    hook.touch()
    return diag.DiagnosticConfig(runtime, tmp_path / "receipts", hook)


def completed_artifacts(folder, scenario):
    folder.mkdir(parents=True, exist_ok=True)
    diag.write_json(
        folder / "response.json",
        {
            "ok": True,
            "mode": "spell",
            "usage": {"total": {"calls": 1}},
            "result": "native-tool-ok",
        },
    )
    (folder / "spell-trace").mkdir()
    (folder / "spell-trace/trace.edn").touch()
    if scenario != diag.Scenario.CONTROL:
        (folder / "spell-retention").mkdir()
        (folder / "spell-retention/events.ednlog").write_text(
            ":kind :model :kind :tool native-tool-ok"
        )


def cancelled_artifacts(folder, scenario):
    folder.mkdir(parents=True)
    retention = folder / "spell-retention"
    retention.mkdir()
    journal = ":event :trace-checkpoint"
    if scenario != diag.Scenario.HARDKILL:
        journal += " :event :jvm-shutdown"
        (folder / "spell-trace").mkdir()
        (folder / "spell-trace/trace.edn").touch()
    (retention / "events.ednlog").write_text(journal)
    (retention / "trace-checkpoint.edn").touch()


def test_import_has_no_operational_side_effects(monkeypatch):
    popen = Mock(side_effect=AssertionError("import launched a JVM"))
    server = Mock(side_effect=AssertionError("import opened a socket"))
    monkeypatch.setattr(diag.subprocess, "Popen", popen)
    monkeypatch.setattr(diag.http.server, "ThreadingHTTPServer", server)
    monkeypatch.setattr(sys, "argv", ["program", "--unrelated"])
    SPEC.loader.exec_module(diag)
    popen.assert_not_called()
    server.assert_not_called()


def test_config_validates_without_creating_output(config):
    config.validate()
    assert not config.output.exists()


@pytest.mark.parametrize(
    "missing",
    ["jre/bin/java", "classes", "lib", "config/agent-profiles/io-tc.agent.edn"],
)
def test_config_reports_missing_runtime(config, missing):
    path = config.runtime / missing
    path.rmdir() if path.is_dir() else path.unlink()
    with pytest.raises(ValueError, match="Missing runtime/hook path"):
        config.validate()


def test_config_rejects_existing_output(config):
    config.output.mkdir()
    with pytest.raises(ValueError, match="new output directory"):
        config.validate()


def test_config_rejects_nonexecutable_java(config):
    (config.runtime / "jre/bin/java").chmod(0o600)
    with pytest.raises(ValueError, match="not executable"):
        config.validate()


@pytest.mark.parametrize("scenario", list(diag.Scenario))
def test_commands_and_request_preserve_fixture(config, scenario):
    folder = config.output / f"jvm-{scenario}"
    command = diag.build_command(config, scenario, folder)
    assert command[0] == str(config.runtime / "jre/bin/java")
    assert ("-i" in command) == (scenario != diag.Scenario.CONTROL)
    assert command[-4:] == [
        "--request",
        str(folder / "request.json"),
        "--response",
        str(folder / "response.json"),
    ]
    request = diag.build_request(config, folder)
    assert request["prompt"] == "Isolated fixture. Return one expression."
    assert request["model"] == "openai-chat-tc:isolated-mock"
    assert request["trace"] is True
    assert request["budget"] == 0
    assert request["retries"] == []


@pytest.mark.parametrize(
    "scenario",
    [diag.Scenario.CONTROL, diag.Scenario.SUCCESS, diag.Scenario.TOOL_PENDING],
)
def test_local_http_records_request_and_supplies_tool(tmp_path, scenario):
    path = tmp_path / "request.json"
    body = {"messages": [{"role": "user", "content": "local fixture"}]}
    with diag.loopback_provider(scenario, path) as url:
        assert url.startswith("http://127.0.0.1:")
        request = Request(
            url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=3) as response:
            result = json.load(response)
        assert json.loads(path.read_text()) == body
        arguments = result["choices"][0]["message"]["tool_calls"][0][
            "function"
        ]["arguments"]
        suffix = json.loads(arguments)["suffix"]
        assert suffix == (
            '\'(io/sh "printf native-tool-ok")'
            if scenario.completes
            else '\'(io/sh "sleep 30")'
        )
        assert result["usage"]["total_tokens"] == 25


@pytest.mark.parametrize(
    "scenario", [diag.Scenario.PENDING, diag.Scenario.HARDKILL]
)
def test_pending_http_releases_worker_on_cleanup(tmp_path, scenario):
    path = tmp_path / "request.json"
    errors = []

    def post(url):
        try:
            with urlopen(Request(url, data=b"{}"), timeout=3):
                pass
        except OSError as exc:
            errors.append(exc)

    with diag.loopback_provider(scenario, path) as url:
        worker = threading.Thread(target=post, args=(url,))
        worker.start()
        deadline = diag.time.monotonic() + 3
        while not path.exists() and diag.time.monotonic() < deadline:
            diag.time.sleep(0.01)
        assert path.exists()
        assert worker.is_alive()
    worker.join(timeout=3)
    assert not worker.is_alive()
    assert errors  # The withheld response closes, rather than inventing usage.


@pytest.mark.parametrize("scenario", list(diag.Scenario))
def test_expected_native_artifacts(tmp_path, scenario):
    if scenario.completes:
        completed_artifacts(tmp_path, scenario)
    else:
        cancelled_artifacts(tmp_path / "run", scenario)
        tmp_path = tmp_path / "run"
    diag.check_artifacts(scenario, tmp_path)


@pytest.mark.parametrize(
    "scenario",
    [diag.Scenario.PENDING, diag.Scenario.TOOL_PENDING, diag.Scenario.HARDKILL],
)
def test_cancelled_run_must_not_synthesize_final_response(tmp_path, scenario):
    folder = tmp_path / "run"
    cancelled_artifacts(folder, scenario)
    (folder / "response.json").write_text("{}")
    with pytest.raises(
        RuntimeError, match="Cancellation produced a final response"
    ):
        diag.check_artifacts(scenario, folder)


@pytest.mark.parametrize(
    "scenario", [diag.Scenario.PENDING, diag.Scenario.HARDKILL]
)
def test_pending_usage_is_not_zero_final_usage(tmp_path, scenario):
    folder = tmp_path / "run"
    cancelled_artifacts(folder, scenario)
    with (folder / "spell-retention/events.ednlog").open("a") as journal:
        journal.write(" :event :provider-usage-checkpoint")
    with pytest.raises(RuntimeError, match="Pending provider usage"):
        diag.check_artifacts(scenario, folder)


def test_hardkill_does_not_invent_shutdown_export(tmp_path):
    folder = tmp_path / "run"
    cancelled_artifacts(folder, diag.Scenario.HARDKILL)
    (folder / "spell-trace").mkdir()
    (folder / "spell-trace/trace.edn").touch()
    with pytest.raises(RuntimeError, match="Hard kill unexpectedly"):
        diag.check_artifacts(diag.Scenario.HARDKILL, folder)


@pytest.mark.parametrize(
    "key", [None, "ok", "mode", "usage", "result", "request"]
)
def test_control_comparison_is_semantic_not_source_identity(tmp_path, key):
    for scenario in (diag.Scenario.CONTROL, diag.Scenario.SUCCESS):
        completed_artifacts(tmp_path / f"jvm-{scenario}", scenario)
        diag.write_json(
            tmp_path / f"{scenario}-actual-http-request.json",
            {"messages": ["same input"]},
        )
    if key == "request":
        diag.write_json(
            tmp_path / "success-actual-http-request.json",
            {"messages": ["changed input"]},
        )
    elif key is not None:
        path = tmp_path / "jvm-success/response.json"
        response = json.loads(path.read_text())
        response[key] = "changed value"
        diag.write_json(path, response)
    if key is None:
        # JSON serialization/formatting changes do not affect the comparison.
        path = tmp_path / "success-actual-http-request.json"
        path.write_text('{ "messages" : [ "same input" ] }')
        diag.compare_control(tmp_path)
    else:
        with pytest.raises(RuntimeError, match="instrumentation changed"):
            diag.compare_control(tmp_path)


def test_boundary_rejects_early_exit(tmp_path):
    process = Mock(pid=123, poll=Mock(return_value=1))
    with pytest.raises(RuntimeError, match="before work boundary"):
        diag.wait_for_boundary(process, diag.Scenario.PENDING, tmp_path, 1)


def test_boundary_requires_actual_http_receipt(tmp_path, monkeypatch):
    retention = tmp_path / "spell-retention"
    retention.mkdir()
    (retention / "events.ednlog").write_text(":kind :model")
    monkeypatch.setattr(diag, "owned_descendants", lambda pid: [])
    with pytest.raises(RuntimeError, match="Timed out"):
        diag.wait_for_boundary(
            Mock(pid=123, poll=Mock(return_value=None)),
            diag.Scenario.PENDING,
            tmp_path,
            0.01,
        )


def test_cleanup_kills_only_owned_matching_children(monkeypatch):
    process = Mock(pid=100, poll=Mock(return_value=None))
    kill = Mock()
    monkeypatch.setattr(diag.os, "kill", kill)
    monkeypatch.setattr(
        diag,
        "owned_descendants",
        lambda pid: [
            diag.ChildProcess(101, "old"),
            diag.ChildProcess(102, "same"),
        ],
    )
    monkeypatch.setattr(
        diag,
        "process_state",
        lambda pid: ("S", "new" if pid == 101 else "same"),
    )
    diag.cleanup_process(process, [], 1)
    process.kill.assert_called_once()
    process.wait.assert_called_once_with(timeout=1)
    kill.assert_called_once_with(102, signal.SIGKILL)


def test_cleanup_does_not_kill_finished_jvm(monkeypatch):
    process = Mock(poll=Mock(return_value=0))
    diag.cleanup_process(process, [], 1)
    process.kill.assert_not_called()
    process.wait.assert_called_once()


def test_process_state_parses_names_with_spaces_and_parentheses(monkeypatch):
    fields = ["S"] + ["0"] * 18 + ["123456"]
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, **kwargs: "42 (a name (with parens)) " + " ".join(fields),
    )
    assert diag.process_state(42) == ("S", "123456")


def test_scenario_cleans_up_on_artifact_failure(config, monkeypatch):
    config.output.mkdir()
    process = Mock(pid=123, returncode=0)
    monkeypatch.setattr(diag.subprocess, "Popen", Mock(return_value=process))
    cleanup = Mock()
    monkeypatch.setattr(diag, "cleanup_process", cleanup)
    with pytest.raises(RuntimeError, match="Native response missing"):
        diag.run_scenario(config, diag.Scenario.SUCCESS)
    cleanup.assert_called_once_with(process, [], config.shutdown_timeout)


def test_scenario_timeout_is_actionable_and_cleans_up(config, monkeypatch):
    config.output.mkdir()
    process = Mock(pid=123)
    process.wait.side_effect = diag.subprocess.TimeoutExpired("java", 30)
    monkeypatch.setattr(diag.subprocess, "Popen", Mock(return_value=process))
    cleanup = Mock()
    monkeypatch.setattr(diag, "cleanup_process", cleanup)
    with pytest.raises(RuntimeError, match="JVM timed out; inspect"):
        diag.run_scenario(config, diag.Scenario.SUCCESS)
    cleanup.assert_called_once()


def test_cli_requires_explicit_paths():
    with pytest.raises(SystemExit) as exc:
        diag.main([])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "marker", [":kind :model", ":kind :tool", "native-tool-ok"]
)
def test_success_requires_each_retention_marker(tmp_path, marker):
    completed_artifacts(tmp_path, diag.Scenario.SUCCESS)
    journal = tmp_path / "spell-retention/events.ednlog"
    journal.write_text(journal.read_text().replace(marker, ""))
    with pytest.raises(RuntimeError, match="Retention journal missing"):
        diag.check_artifacts(diag.Scenario.SUCCESS, tmp_path)


def test_control_cannot_write_hook_events(tmp_path):
    completed_artifacts(tmp_path, diag.Scenario.CONTROL)
    (tmp_path / "spell-retention").mkdir()
    (tmp_path / "spell-retention/events.ednlog").touch()
    with pytest.raises(RuntimeError, match="Control unexpectedly"):
        diag.check_artifacts(diag.Scenario.CONTROL, tmp_path)


@pytest.mark.parametrize(
    "artifact",
    ["spell-trace/trace.edn", "spell-retention/trace-checkpoint.edn"],
)
def test_graceful_cancellation_requires_both_trace_artifacts(
    tmp_path, artifact
):
    folder = tmp_path / "run"
    cancelled_artifacts(folder, diag.Scenario.TOOL_PENDING)
    (folder / artifact).unlink()
    with pytest.raises(RuntimeError, match="missing"):
        diag.check_artifacts(diag.Scenario.TOOL_PENDING, folder)


@pytest.mark.parametrize(
    "marker", [":event :jvm-shutdown", ":event :trace-checkpoint"]
)
def test_cancellation_requires_journal_events(tmp_path, marker):
    folder = tmp_path / "run"
    cancelled_artifacts(folder, diag.Scenario.PENDING)
    journal = folder / "spell-retention/events.ednlog"
    journal.write_text(journal.read_text().replace(marker, ""))
    with pytest.raises(RuntimeError, match="did not run|missing"):
        diag.check_artifacts(diag.Scenario.PENDING, folder)


def test_boundary_failure_preserves_observed_child_ownership(
    tmp_path, monkeypatch
):
    child = diag.ChildProcess(456, "start-time")
    monkeypatch.setattr(diag, "owned_descendants", lambda pid: [child])
    observed = []
    with pytest.raises(RuntimeError, match="before work boundary"):
        diag.wait_for_boundary(
            Mock(pid=123, poll=Mock(return_value=1)),
            diag.Scenario.TOOL_PENDING,
            tmp_path,
            1,
            observed,
        )
    assert observed == [child]


@pytest.mark.parametrize("invalid", [False, {"unexpected": "usage"}])
def test_success_requires_real_ok_and_usage(tmp_path, invalid):
    completed_artifacts(tmp_path, diag.Scenario.SUCCESS)
    path = tmp_path / "response.json"
    response = json.loads(path.read_text())
    response["ok" if invalid is False else "usage"] = invalid
    diag.write_json(path, response)
    with pytest.raises(RuntimeError, match="reports failure|exactly one"):
        diag.check_artifacts(diag.Scenario.SUCCESS, tmp_path)
