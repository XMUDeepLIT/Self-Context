"""Offline native asset validation. No SDK imports or network operations."""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from email.parser import Parser
from pathlib import Path
from urllib.parse import urlsplit

from harnesses.native.tb_actor_fixtures import verified_project_tests

CONNECTION_KEYS = (
    "E2B_API_URL",
    "E2B_SANDBOX_URL",
    "E2B_API_KEY",
    "AGENTENV_OWNER",
)
FORBIDDEN_PARTS = {".git", "__pycache__", "jobs", "logs", "workspaces", ".env"}


def validate_connection(env):
    """Validate explicit AgentENV API, sandbox, credential, and owner inputs."""
    missing = [key for key in CONNECTION_KEYS if not env.get(key, "").strip()]
    if missing:
        raise ValueError(
            "Required environment variables: " + ", ".join(missing)
        )
    for key in CONNECTION_KEYS[:2]:
        url = urlsplit(env[key])
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username
            or url.password
        ):
            raise ValueError(f"Invalid endpoint in {key}")
    if not re.fullmatch(r"[A-Za-z0-9_.:@-]{1,128}", env["AGENTENV_OWNER"]):
        raise ValueError(
            "AGENTENV_OWNER must be an explicit metadata identifier"
        )


def validate_template_map(path: Path, task_ids=None):
    """Validate canonical task names and their explicit template identifiers."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not data:
        raise ValueError(
            "Template map must be a nonempty task-id -> template-id object"
        )
    for key, value in data.items():
        if not isinstance(key, str) or not re.fullmatch(
            r"[A-Za-z0-9_.-]+", key
        ):
            raise ValueError("Unsafe task id in template map")
        if not isinstance(value, str) or not re.fullmatch(
            r"[A-Za-z0-9_.:/-]+", value
        ):
            raise ValueError(f"Invalid explicit template for {key}")
    if task_ids is not None and set(data) != set(task_ids):
        raise ValueError(
            "Template map must cover exactly the supplied task set"
        )
    return data


def digest_tree(root: Path, *, task_assets=False):
    """Hash asset files, rejecting symlinks and runtime artifacts."""
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Asset must be an ordinary directory: {root}")
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_symlink():
            raise ValueError(f"Symlink is not permitted: {relative}")
        parts = relative.parts
        # Official task fixtures can legitimately be named logs/, jobs/ or .env.
        # Preserve those benchmark inputs, but never accept evaluation run
        # output
        # or live credential files at the asset root. This mode is explicit.
        fixture = task_assets and (
            (len(parts) > 1 and parts[0] in {"assets", "tasks"})
            or (len(parts) > 2 and parts[1] in {"environment", "tests"})
            or (len(parts) == 2 and parts[1] in {"instruction.md", "task.toml"})
        )
        forbidden = {".git", "__pycache__"} if fixture else FORBIDDEN_PARTS
        if set(parts) & forbidden:
            raise ValueError(
                f"Runtime/private material is not permitted: {relative}"
            )
        if path.is_file():
            raw = path.read_bytes()
            if (
                not fixture
                and len(raw) < 8 * 1024 * 1024
                and b"\x00" not in raw
            ):
                text = raw.decode("utf-8", errors="replace")
                if re.search(
                    (
                        r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{16,}|-----BEGIN "
                        r"(?:RSA |OPENSSH |EC )?PRIVATE KEY-----"
                    ),
                    text,
                ):
                    raise ValueError(
                        f"Potential embedded credential: {relative}"
                    )
            files[relative.as_posix()] = hashlib.sha256(raw).hexdigest()
    if not files:
        raise ValueError(f"Empty asset directory: {root}")
    return files


def verify_manifest(root: Path, manifest_path: Path, *, task_assets=False):
    """Compare supplied native assets with their recorded digest manifest."""
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("schema") != 1
        or not manifest.get("source")
        or not manifest.get("license")
    ):
        raise ValueError(
            "Manifest requires schema=1, source, license and files"
        )
    if manifest.get("files") != digest_tree(root, task_assets=task_assets):
        raise ValueError(f"Asset digest manifest mismatch: {root}")
    return manifest


def validate_tasks(root: Path, benchmark: str, expected_count=None):
    """Check canonical native task layouts, budgets, and verifier isolation."""
    count = (
        expected_count
        if expected_count is not None
        else {"terminal-bench": 89, "qwenclawbench": 100, "bcp-clm": 830}[
            benchmark
        ]
    )
    tasks = sorted(path for path in root.iterdir() if path.is_dir())
    if len(tasks) != count:
        raise ValueError(
            f"{benchmark} requires {count} tasks, found {len(tasks)}"
        )
    for task in tasks:
        for name in (
            "instruction.md",
            "task.toml",
            "environment",
            "tests/test.sh",
        ):
            if not (task / name).exists():
                raise ValueError(f"{task.name}: missing {name}")
        config = tomllib.loads((task / "task.toml").read_text())
        if config.get("schema_version") != "1.1":
            raise ValueError(f"{task.name}: expected Harbor task schema 1.1")
        for section in ("agent", "verifier", "environment"):
            if not isinstance(config.get(section), dict):
                # Keep ValueError for the existing schema-validation API.
                raise ValueError(f"{task.name}: missing [{section}]")  # noqa: TRY004
        # Only packaged, byte-bound TB project tests are actor inputs. QC's
        # independent workspace/verifier boundary is deliberately unchanged.
        project_tests = (
            verified_project_tests(task)
            if benchmark == "terminal-bench"
            else set()
        )
        # Grading data belongs to the verifier, never the actor template
        # payload.
        for path in (task / "environment").rglob("*"):
            project_fixture = (
                benchmark == "qwenclawbench"
                and path.is_relative_to(task / "environment/workspace")
            )
            if project_fixture:
                if path.name in {
                    "qc_grade.py",
                    "to_openclaw.py",
                    "mini_edn.py",
                }:
                    raise ValueError(
                        f"QC verifier helper leaked into actor workspace: "
                        f"{path}"
                    )
            elif (
                path.name in {"tests", "test.sh", "solution.sh", "task.json"}
                and path not in project_tests
            ):
                raise ValueError(
                    f"Verifier material in actor environment: {path}"
                )
        for section in ("environment", "verifier", "agent"):
            if config[section].get("env"):
                raise ValueError(
                    f"{task.name}: move embedded [{section}.env] into "
                    f"runtime configuration"
                )
    if benchmark == "qwenclawbench":
        source = Path(__file__).resolve().parents[1] / "qwenclawbench"
        # Resolve benchmark-specific assets only for that benchmark.
        # pylint: disable-next=import-outside-toplevel
        from harnesses.qwenclawbench.convert import TEST_SH

        required = {
            name: (source / "upstream" / name).read_bytes()
            for name in ("lib_grading.py", "lib_agent.py", "lib_tasks.py")
        }
        required.update(
            {
                name: (source / "grader" / name).read_bytes()
                for name in ("qc_grade.py", "to_openclaw.py", "mini_edn.py")
            }
        )
        required["test.sh"] = TEST_SH.encode()
        for task in tasks:
            for name, content in required.items():
                file = task / "tests" / name
                if not file.is_file() or file.read_bytes() != content:
                    raise ValueError(
                        f"{task.name}: original QC verifier binding "
                        f"changed: {name}"
                    )
            spec = json.loads((task / "tests/task.json").read_text())
            if spec.get("task_id") != task.name:
                raise ValueError(
                    f"{task.name}: QC verifier task identity mismatch"
                )
    return [task.name for task in tasks]


def verify_qc_workspace(task: Path, dataset: Path):
    """Only task-provided workspace fixtures may enter an installed QC actor.

    Project tests/log fixtures are legitimate public inputs. Hidden benchmark
    verifier files are not. Compare every actor file with workspace_files from
    the vetted task spec and the original dataset assets, without running code.
    """
    spec = json.loads((task / "tests/task.json").read_text())
    expected = {}

    def parents(relative):
        for parent in relative.parents:
            if str(parent) != ".":
                expected[parent.as_posix()] = "directory"

    for item in spec["workspace_files"]:
        for key in ("path", "source", "dest"):
            if key in item and (
                Path(item[key]).is_absolute() or ".." in Path(item[key]).parts
            ):
                raise ValueError("QC workspace fixture path escapes its root")
        if "content" in item:
            relative = Path(item["path"])
            parents(relative)
            expected[relative.as_posix()] = hashlib.sha256(
                item["content"].encode()
            ).hexdigest()
            continue
        asset = dataset / "assets"
        source = next(
            (
                candidate
                for candidate in (
                    asset / task.name / item["source"],
                    asset / item["source"],
                )
                if candidate.exists()
            ),
            None,
        )
        if source is None:
            raise ValueError(
                f"Missing original QC workspace fixture for {task.name}"
            )
        destination = Path(item["dest"])
        if source.is_dir():
            expected[destination.as_posix()] = "directory"
            parents(destination)
            for file in source.rglob("*"):
                relative = destination / file.relative_to(source)
                parents(relative)
                expected[relative.as_posix()] = (
                    "directory"
                    if file.is_dir()
                    else hashlib.sha256(file.read_bytes()).hexdigest()
                )
        else:
            parents(destination)
            expected[destination.as_posix()] = hashlib.sha256(
                source.read_bytes()
            ).hexdigest()
    actual = {}
    workspace = task / "environment/workspace"
    for file in workspace.rglob("*"):
        if file.is_symlink():
            raise ValueError("QC workspace links are not permitted")
        actual[file.relative_to(workspace).as_posix()] = (
            "directory"
            if file.is_dir()
            else hashlib.sha256(file.read_bytes()).hexdigest()
        )
    if expected != actual:
        raise ValueError(
            f"QC actor workspace differs from original task-provided "
            f"fixtures: {task.name}"
        )


def validate_dependency(root: Path, name: str, required_files):
    """Check the dependency's required layout and declared package version."""
    if not required_files:
        raise ValueError(f"Missing dependency file inventory: {name}")
    for relative in required_files:
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"Unsafe dependency inventory path: {relative}")
        source = root / path
        if (
            not source.is_file()
            or source.is_symlink()
            or not source.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError(
                f"{name}: required file missing or linked outside source: "
                f"{relative}"
            )
    if name == "harbor16":

        metadata = Parser().parsestr(
            (root / "harbor-0.16.1.dist-info/METADATA").read_text()
        )
        if metadata.get("Version") != "0.16.1":
            raise ValueError("Native Harbor 0.16.1 package export required")
    elif name in {"harbor", "mini_swe"}:
        project = tomllib.loads((root / "pyproject.toml").read_text())[
            "project"
        ]
        version = project.get("version")
        if name == "mini_swe" and version is None:
            match = re.search(
                r"__version__\s*=\s*['\"]([^'\"]+)",
                (root / "src/minisweagent/__init__.py").read_text(),
            )
            version = match.group(1) if match else None
        expected = "0.20.0" if name == "harbor" else "2.4.6"
        if version != expected:
            raise ValueError(
                f"Native "
                f"{"Harbor" if name == "harbor" else "mini-swe-agent"} "
                f"{expected} required"
            )
    elif name == "offline_bundle" and not (root / "install.sh").is_file():
        raise ValueError("Offline bundle requires install.sh")


def validate_profile(path: Path):
    """Validate native tasks, dependencies, manifests, and backend settings."""
    data = json.loads(path.read_text())
    required = {
        "schema",
        "benchmark",
        "tasks",
        "task_manifest",
        "owner",
        "assets",
    }
    if not required <= data.keys() or data["schema"] != 1:
        raise ValueError("Invalid native profile schema")
    if data["benchmark"] not in {"terminal-bench", "qwenclawbench", "bcp-clm"}:
        raise ValueError(
            "Native profile supports Terminal-Bench, QwenClawBench and BCP CLM"
        )
    backend = data.get("backend", "agentenv")
    if data["benchmark"] == "bcp-clm":
        if "backend" not in data or backend not in {"docker", "agentenv"}:
            raise ValueError(
                "BCP profile requires an explicit docker or agentenv "
                "backend; restage the profile"
            )
    elif backend != "agentenv":
        raise ValueError(
            "TB/QC require AgentENV; Docker/DinD backends are not permitted"
        )
    if backend == "docker" and "template_map" in data:
        raise ValueError(
            "Docker BCP must not include AgentENV template aliases"
        )
    if backend == "agentenv" and not data.get("template_map"):
        raise ValueError("AgentENV profile requires an explicit template map")
    base = path.resolve().parent

    def resolve(value: str) -> Path:
        """Resolve one resource path relative to its profile."""
        return (base / value).resolve()

    root = resolve(data["tasks"])
    verify_manifest(root, resolve(data["task_manifest"]), task_assets=True)
    ids = validate_tasks(root, data["benchmark"])
    if backend == "agentenv":
        validate_template_map(resolve(data["template_map"]), ids)
    if not re.fullmatch(r"[A-Za-z0-9_.:@-]{1,128}", data["owner"]):
        raise ValueError("Explicit owner required")
    assets = data["assets"]
    harbor_version = data.get("harbor_version", "0.20.0")
    if harbor_version not in {"0.20.0", "0.16.1"}:
        raise ValueError("Native Harbor 0.20.0 or CLM Harbor 0.16.1 required")
    requirements = (
        ("harbor",)
        if harbor_version == "0.16.1"
        else ("harbor", "mini_swe", "offline_bundle")
    )
    if data["benchmark"] == "bcp-clm" and harbor_version != "0.16.1":
        raise ValueError("BCP CLM requires its separate Harbor 0.16.1 profile")
    for name in requirements:
        if name not in assets:
            raise ValueError(f"Missing external dependency: {name}")
    provenance = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "configs/provenance/native_sources.json"
        ).read_text()
    )
    for name, asset in assets.items():
        verify_manifest(
            resolve(asset["path"]),
            resolve(asset["manifest"]),
            task_assets=(name == "qc_dataset"),
        )
        source_key = (
            "harbor16"
            if name == "harbor" and harbor_version == "0.16.1"
            else name
        )
        required_files = provenance["external_required_files"].get(
            source_key, []
        )
        if name in requirements or required_files:
            validate_dependency(
                resolve(asset["path"]), source_key, required_files
            )
    if data["benchmark"] == "bcp-clm":
        # Resolve benchmark-specific assets only for that benchmark.
        # pylint: disable-next=import-outside-toplevel
        from harnesses.bcp_clm import (
            COMPOSE,
            DOCKERFILE,
            INSTRUCTION,
            TEST_SH,
            TOML,
            canonical_rows,
            verify_skill,
        )

        runtime = data.get("runtime", {})
        expected_engine = (
            "harbor.environments.docker.docker:DockerEnvironment"
            if backend == "docker"
            else "harnesses.native.agentenv16:ClmAgentEnv"
        )
        if (
            runtime.get("backend") != backend
            or runtime.get("engine") != expected_engine
        ):
            raise ValueError(
                "BCP runtime engine metadata must match the staged backend"
            )
        if runtime.get("image_reference") != "python:3.13-slim":
            raise ValueError("BCP image reference must be python:3.13-slim")
        if (
            runtime.get("source_dockerfile_sha256")
            != hashlib.sha256(DOCKERFILE.encode()).hexdigest()
        ):
            raise ValueError("BCP Dockerfile digest mismatch")
        if runtime.get("host_network") is not (backend == "docker"):
            raise ValueError(
                "BCP network metadata must match the selected backend"
            )
        if (
            backend == "docker"
            and runtime.get("source_compose_sha256")
            != hashlib.sha256(COMPOSE.encode()).hexdigest()
        ):
            raise ValueError("BCP Compose digest mismatch")
        if "bcp_skill" not in assets:
            raise ValueError("BCP requires the staged run-owned skill asset")
        verify_skill(resolve(assets["bcp_skill"]["path"]))
        host = resolve(data["host_tasks"])
        if hashlib.sha256(host.read_bytes()).hexdigest() != data.get(
            "host_tasks_sha256"
        ):
            raise ValueError("Canonical host-only BCP source changed")
        rows = canonical_rows(host)
        if set(ids) != {str(row["task_id"]) for row in rows}:
            raise ValueError(
                "BCP actor task identity differs from canonical830"
            )
        for row in rows:
            task = root / str(row["task_id"])
            if (task / "instruction.md").read_text() != INSTRUCTION.format(
                question=row["question"].strip()
            ):
                raise ValueError(
                    "BCP actor instruction must use the question-only "
                    "construction"
                )
            if (task / "tests/test.sh").read_text() != TEST_SH:
                raise ValueError("BCP extraction verifier changed")
            expected_files = (
                {"Dockerfile", "docker-compose.yaml"}
                if backend == "docker"
                else {"Dockerfile"}
            )
            if {
                p.name for p in (task / "environment").iterdir()
            } != expected_files:
                raise ValueError(
                    "Unexpected BCP actor payload; canonical gold stays on host"
                )
            if (task / "environment/Dockerfile").read_text() != DOCKERFILE:
                raise ValueError("BCP canonical Dockerfile changed")
            if (task / "task.toml").read_text() != TOML.format(
                tid=str(row["task_id"]), agent_timeout=7200.0
            ):
                raise ValueError(
                    "BCP canonical task environment declaration changed"
                )
            if (
                backend == "docker"
                and (task / "environment/docker-compose.yaml").read_text()
                != COMPOSE
            ):
                raise ValueError(
                    "BCP original direct-Docker host-network compose changed"
                )
    if data["benchmark"] == "qwenclawbench":
        if "qc_dataset" not in assets:
            raise ValueError("QC requires tasks/assets in qc_dataset")
        qc = resolve(assets["qc_dataset"]["path"])
        if (
            len(list((qc / "tasks").glob("task_*.md"))) != 100
            or not (qc / "assets").is_dir()
        ):
            raise ValueError(
                "QC v1.1 requires 100 original task markdown files and "
                "assets directory"
            )
        for tid in ids:
            verify_qc_workspace(root / tid, qc)
    return data
