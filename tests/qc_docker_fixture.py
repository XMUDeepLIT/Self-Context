"""Subprocess-only CPU synthetic QC adapter exercise (not a model evaluation)."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

from harnesses.qwenclawbench.settings import QwenClawSettings


def main():
    directory = Path(sys.argv[1])
    home = directory / "home"
    home.mkdir()
    (home / "openclaw.json").write_text(
        json.dumps(
            {
                "models": {
                    "providers": {"test": {"models": [{"id": "model"}]}}
                },
                "agents": {"defaults": {"model": {}}},
            }
        )
    )
    runtime = directory / "runtime.env"
    runtime.write_text("OPENAI_API_KEY=synthetic-actor\n")
    runtime.chmod(0o600)
    settings = QwenClawSettings(
        model="Qwen3.6-27B",
        provider="test",
        policy="self-context",
        run_name="cpu-contract",
        base_url="http://192.0.2.1:8420/v1",
        openclaw_home=home,
        runtime_environment=runtime,
        template="unused",
        owner="synthetic",
        backend="docker",
        docker_network="none",
        docker_image=sys.argv[2],
        requested_cpu=1,
        requested_memory_mb=128,
    )
    namespace = runpy.run_module(
        "harnesses.qwenclawbench.runner",
        init_globals={"NATIVE_SETTINGS": settings},
    )
    task = SimpleNamespace(
        task_id="synthetic-" + directory.name,
        timeout_seconds=30,
        prompt="synthetic fixture",
        grading_type="automated",
        workspace_files=[{"path": "input.txt", "content": "input"}],
        automated_checks="""```python
from pathlib import Path
def grade(transcript, workspace):
    return {"final_tool_result": float(transcript[-2]["message"]["content"] == "final"),
            "workspace": float((Path(workspace) / "answer.txt").read_text() == "final")}
```""",
    )
    result = namespace["lib_docker"].execute_task_in_docker(
        task=task,
        model_id="test/Qwen3.6-27B",
        run_id=directory.name,
        skill_dir=directory,
    )
    assert result["exit_code"] == 0, result
    assert result["status"] == "success", result
    grade = namespace["lib_grading"].grade_task(
        task=task,
        execution_result=result,
        skill_dir=directory,
    )
    assert grade.score == 1, grade
    assert not namespace["_owned_containers"]
    probe = namespace["AgentEnvContainer"]("synthetic-exit-and-timeout")
    try:
        probe.start()
        assert probe.exec(["sh", "-c", "exit 7"]).returncode == 7
        timed = probe.exec(["sleep", "3"], timeout=1)
        assert timed.returncode != 0 and "timed out" in timed.stderr
    finally:
        probe.stop()
    assert not namespace["_owned_containers"]
    (directory / "execution.json").write_text(json.dumps(result))
    (directory / "grading.json").write_text(json.dumps(grade.to_dict()))
    (directory / "transcript.json").write_text(json.dumps(result["transcript"]))


if __name__ == "__main__":
    main()
