"""Convert QwenClawBench tasks to Harbor jobs."""

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = HERE
Q = HERE
IMAGE = None

DOCKERFILE = """FROM {IMAGE}
USER root
ENTRYPOINT []
# the base image health-checks its gateway (node dist/docker-healthcheck.js, relative to /app);
# no gateway runs here and WORKDIR moves, so harbor would see the container as unhealthy
HEALTHCHECK NONE
COPY workspace/ /home/node/workspace/
RUN chown -R node:node /home/node/workspace
WORKDIR /home/node/workspace
CMD ["sleep", "infinity"]
"""

TEST_SH = """#!/bin/bash
# Official QwenClawBench grading (automated grade() + LLM judge) of this trial; see qc_grade.py.
export http_proxy= https_proxy= HTTP_PROXY= HTTPS_PROXY= NO_PROXY='*' no_proxy='*'
mkdir -p /logs/verifier
python3 /tests/qc_grade.py /tests/task.json /home/node/workspace /logs/agent /logs/verifier
"""


def toml_str(s: str) -> str:
    """Quote a task value as a TOML string."""
    return json.dumps(s, ensure_ascii=False)


def task_toml(t) -> str:
    """Build native task configuration with the original grading metadata."""
    return f"""schema_version = "1.1"
artifacts = []

[task]
name = {toml_str("qwenclawbench/" + t.task_id)}
description = {toml_str(t.name)}
keywords = [{toml_str(t.category)}]

[metadata]
category = {toml_str(t.category)}
grading_type = {toml_str(t.grading_type)}
official_timeout_seconds = {int(t.timeout_seconds)}

[verifier]
timeout_sec = 7200.0

[agent]
timeout_sec = {float(t.timeout_seconds)}

[environment]
build_timeout_sec = 1200.0
cpus = 4
memory_mb = 8192
storage_mb = 20480
gpus = 0
allow_internet = true
mcp_servers = []

[solution.env]
"""


def build(t, out: Path, assets: Path) -> None:
    """Convert supplied QwenClawBench tasks to the native Harbor task layout."""
    if (
        not t.task_id
        or Path(t.task_id).name != t.task_id
        or t.task_id in (".", "..")
    ):
        raise ValueError("Unsafe task identifier")
    for spec in t.workspace_files:
        for key in ("path", "source", "dest"):
            if key in spec and (
                Path(spec[key]).is_absolute() or ".." in Path(spec[key]).parts
            ):
                raise ValueError(
                    "Workspace paths must stay within their supplied asset root"
                )
    d = out / t.task_id
    if d.exists():
        shutil.rmtree(d)
    ws = d / "environment" / "workspace"
    ws.mkdir(parents=True)
    for (
        spec
    ) in (
        t.workspace_files
    ):  # same lookup as lib_docker.prepare_docker_workspace
        if "content" in spec:
            p = ws / spec["path"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(spec["content"], encoding="utf-8")
            continue
        src = None
        for c in (assets / t.task_id / spec["source"], assets / spec["source"]):
            if c.exists():
                src = c
                break
        if src is None:
            raise FileNotFoundError(f"{t.task_id}: asset {spec["source"]}")
        dst = ws / spec["dest"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)
    (d / "environment" / "Dockerfile").write_text(
        DOCKERFILE.replace("{IMAGE}", IMAGE)
    )
    (d / "instruction.md").write_text(t.prompt, encoding="utf-8")
    (d / "task.toml").write_text(task_toml(t), encoding="utf-8")
    tests = d / "tests"
    tests.mkdir()
    for f in ("lib_grading.py", "lib_agent.py", "lib_tasks.py"):
        shutil.copy2(HERE / "upstream" / f, tests / f)
    for f in ("qc_grade.py", "to_openclaw.py", "mini_edn.py"):
        shutil.copy2(HERE / "grader" / f, tests / f)
    spec = {
        k: getattr(t, k)
        for k in (
            "task_id",
            "name",
            "category",
            "grading_type",
            "timeout_seconds",
            "workspace_files",
            "prompt",
            "expected_behavior",
            "grading_criteria",
            "automated_checks",
            "llm_judge_rubric",
            "grading_weights",
            "frontmatter",
        )
    }
    (tests / "task.json").write_text(
        json.dumps(spec, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8",
    )
    (tests / "test.sh").write_text(TEST_SH)
    (tests / "test.sh").chmod(0o755)


def main():
    """Convert an explicit QwenClawBench dataset to native task assets."""
    global IMAGE
    ap = argparse.ArgumentParser(
        description=(
            "Convert verified original QC v1.1 tasks for native Harbor "
            "policies; no images are built."
        )
    )
    ap.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="vetted tasks/ and assets/ directory",
    )
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    environment = ap.add_mutually_exclusive_group(required=True)
    environment.add_argument(
        "--image", help="image reference including @sha256:"
    )
    environment.add_argument(
        "--prebuilt-template", help="use an existing OpenClaw template"
    )
    a = ap.parse_args()
    # Task sources must be mounted before loading the native loader.
    # pylint: disable-next=import-outside-toplevel
    from harnesses.native.assets import verify_manifest

    verify_manifest(a.dataset, a.manifest, task_assets=True)
    if a.image and (
        "@sha256:" not in a.image or len(a.image.rsplit("@sha256:", 1)[1]) != 64
    ):
        ap.error("Image mode requires an @sha256: digest")
    map_path = a.out.with_name(a.out.name + ".templates.json")
    if a.prebuilt_template and map_path.exists():
        ap.error("Template map output already exists")
    if a.out.exists():
        ap.error("Output exists; use a new directory")
    # Prebuilt templates supply the environment; image mode uses the given
    # digest.
    IMAGE = a.image or "qwenclaw/openclaw:2026.7.35"
    sys.path.insert(0, str(HERE / "upstream"))
    # Task sources must be mounted before loading the native loader.
    # pylint: disable-next=import-outside-toplevel
    from lib_tasks import TaskLoader

    tasks = TaskLoader(a.dataset / "tasks").load_all_tasks()
    if len(tasks) != 100 or len({task.task_id for task in tasks}) != 100:
        ap.error("QC v1.1 requires exactly 100 tasks")
    a.out.mkdir(parents=True)
    for task in tasks:
        build(task, a.out, a.dataset / "assets")
    if a.prebuilt_template:
        # Task sources must be mounted before loading the native loader.
        # pylint: disable-next=import-outside-toplevel
        from harnesses.native.assets import validate_template_map

        mapping = {task.task_id: a.prebuilt_template for task in tasks}
        with map_path.open("x") as handle:
            json.dump(mapping, handle, indent=2)
            handle.write("\n")
        validate_template_map(map_path, list(mapping))
    print(f"Converted {len(tasks)} tasks to {a.out}")


if __name__ == "__main__":
    main()
