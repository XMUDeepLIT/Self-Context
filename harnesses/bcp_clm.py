"""BCP CLM task construction and host-only canonical episode conversion.

No sandbox, model, service or image requests are made by this module.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from urllib.parse import urlsplit

INSTRUCTION = (
    "Answer the question below by researching a fixed document corpus. The "
    "corpus is reachable only through the `search`, `get_document` and "
    "`finish` shell commands described in your skill. Work from evidence you "
    "have read.\n\nWhen you have the answer, record it with\n    finish "
    '\'{{"answer": "<short answer>"}}\'\n(it is written to /app/answer.txt) '
    "and then submit. Keep the answer as short as possible -- just the "
    "entity, number or phrase asked for.\n\nQuestion: {question}\n"
)
TOML = (
    'schema_version = "1.1"\nartifacts = []\n\n[task]\nname = '
    '"bcp/{tid}"\ndescription = "BrowseComp-Plus question {tid}"\nkeywords = '
    '["deep-research"]\n\n[verifier]\ntimeout_sec = '
    "120.0\n\n[agent]\ntimeout_sec = "
    "{agent_timeout}\n\n[environment]\nbuild_timeout_sec = "
    '600.0\ndocker_image = "python:3.13-slim"\ncpus = 1\nmemory_mb = '
    "1024\nstorage_mb = 2048\ngpus = 0\nallow_internet = true\nmcp_servers = "
    "[]\n\n[verifier.env]\n\n[environment.env]\n\n[solution.env]\n"
)
TEST_SH = (
    "#!/bin/bash\nmkdir -p /logs/verifier\ncp /app/answer.txt "
    "/logs/verifier/answer.txt 2>/dev/null || : > "
    "/logs/verifier/answer.txt\necho 0 > /logs/verifier/reward.txt\n"
)
DOCKERFILE = "FROM python:3.13-slim\nWORKDIR /app\n"
COMPOSE = "services:\n  main:\n    network_mode: host\n"


def select_backend(
    backend: str | None = None, *, profile_backend: str | None = None
) -> str:
    """BCP alone defaults to direct host Docker, never DinD/fallback."""
    selected = (
        backend
        or os.environ.get("BCP_CLM_BACKEND")
        or profile_backend
        or "docker"
    )
    if selected not in {"docker", "agentenv"}:
        raise ValueError("BCP_CLM_BACKEND/--backend must be docker or agentenv")
    if profile_backend is not None and selected != profile_backend:
        raise ValueError(
            "Backend differs from staged profile; restage explicitly "
            "instead of falling back"
        )
    return selected


def runtime_record(backend: str, evidence: Path | None = None) -> dict:
    """Record backend settings and optional allowlisted image observations.

    The input may contain site credentials; only image identity fields are
    copied.
    No Docker daemon or network requests are made here.
    """
    record = {
        "backend": backend,
        "engine": (
            "harbor.environments.docker.docker:DockerEnvironment"
            if backend == "docker"
            else "harnesses.native.agentenv16:ClmAgentEnv"
        ),
        "image_reference": "python:3.13-slim",
        "source_dockerfile_sha256": (
            hashlib.sha256(DOCKERFILE.encode()).hexdigest()
        ),
        "host_network": backend == "docker",
    }
    if backend == "docker":
        record["source_compose_sha256"] = hashlib.sha256(
            COMPOSE.encode()
        ).hexdigest()
    if evidence is not None:
        evidence = Path(evidence)
        raw = json.loads(evidence.read_text(encoding="utf-8"))
        data = raw.get("bcp_clm", raw)
        if "python313" in data:
            image = data["python313"]
            image_id = image.get("Id")
            platform_manifest = None
        elif "daemon_image_config_digest" in data:
            image_id = data["daemon_image_config_digest"]
            platform_manifest = data.get("base_platform_manifest")
        else:
            raise ValueError(
                "BCP runtime evidence requires python313.Id or "
                "daemon_image_config_digest"
            )
        observed = {}
        for key, value in (
            ("image_config_digest", image_id),
            ("platform_manifest", platform_manifest),
        ):
            if value is not None:
                if not isinstance(value, str) or not re.fullmatch(
                    r"sha256:[0-9a-f]{64}", value
                ):
                    raise ValueError(f"Invalid BCP image digest: {key}")
                observed[key] = value
        record["observed_current"] = observed
        record["observation_source"] = {
            "file": evidence.name,
            "sha256": hashlib.sha256(evidence.read_bytes()).hexdigest(),
        }
    return record


def _expected_core_digest():
    """Read the recorded canonical BCP task-field digest."""
    source = (
        Path(__file__).resolve().parents[1]
        / "configs/provenance/bcp_sources.json"
    )
    return json.loads(source.read_text())["expected"]["tasks_core_sha256"]


def canonical_rows(tasks: Path, *, expected_count=830):
    """Load the canonical BCP task rows in native job order."""
    rows = [
        json.loads(line)
        for line in Path(tasks).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = [str(row["task_id"]) for row in rows]
    if len(rows) != expected_count or len(set(ids)) != expected_count:
        raise ValueError(
            f"Expected {expected_count} unique canonical BCP tasks"
        )
    for row in rows:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(row["task_id"])) or str(
            row["task_id"]
        ) in (".", ".."):
            raise ValueError("Unsafe BCP task id")
        if (
            not isinstance(row.get("question"), str)
            or not row["question"].strip()
            or "answer" not in row
        ):
            raise ValueError(
                "Canonical BCP rows require question and host answer"
            )
    keys = ("task_id", "question", "answer", "domain")
    core = [{key: row[key] for key in keys} for row in rows]
    digest = hashlib.sha256(
        json.dumps(
            core, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    if digest != _expected_core_digest():
        raise ValueError("BCP input differs from the canonical830 core")
    return rows


def verify_skill(skill: Path):
    """Only the service URL may differ from the packaged skill."""
    source = Path(__file__).resolve().parents[1] / "baselines/clm/bcp_skill"
    for name in ("SKILL.md", "search", "get_document", "finish"):
        if (Path(skill) / name).read_bytes() != (source / name).read_bytes():
            raise ValueError(f"BCP skill changed: {name}")
    trees = []
    for path in (source / "_bcp_call.py", Path(skill) / "_bcp_call.py"):
        tree = ast.parse(path.read_text())
        bindings = [
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "URL"
        ]
        if len(bindings) != 1:
            raise ValueError("Unknown BCP skill URL binding")
        if path.parent == Path(skill):
            value = bindings[0].value
            if not isinstance(value, ast.Constant) or not isinstance(
                value.value, str
            ):
                raise ValueError(
                    "BCP run-owned skill needs an explicit service URL"
                )
            url = urlsplit(value.value)
            if (
                url.scheme not in ("http", "https")
                or not url.hostname
                or url.username
                or url.password
            ):
                raise ValueError("Invalid BCP skill service URL")
        bindings[0].value = ast.Constant(value="EXPLICIT_SERVICE_URL")
        trees.append(ast.dump(tree, include_attributes=False))
    if trees[0] != trees[1]:
        raise ValueError(
            "BCP skill implementation differs beyond service URL binding"
        )


def _manifest(root: Path, path: Path, source: str, *, task_assets=False):
    """Write a digest inventory for prepared native task assets."""
    # Native resources are loaded after profile and checkout selection.
    # pylint: disable-next=import-outside-toplevel
    from harnesses.native.assets import digest_tree

    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "source": source,
                "license": "BCP task license and CLM source notices apply",
                "files": digest_tree(root, task_assets=task_assets),
            },
            indent=2,
        )
        + "\n"
    )


def stage_tasks(
    tasks: Path,
    output: Path,
    *,
    service_url: str,
    owner: str,
    harbor_asset: Path,
    harbor_manifest: Path,
    backend: str | None = None,
    template: str | None = None,
    skill_source: Path | None = None,
    runtime_evidence: Path | None = None,
) -> Path:
    """Stage host-Docker BCP tasks; AgentENV is explicit and optional.

    The actor receives only question instructions, never canonical host gold.
    Docker requires neither an AgentENV template nor E2B connection variables.
    """
    # Native resources are loaded after profile and checkout selection.
    # pylint: disable-next=import-outside-toplevel
    from harnesses.native.assets import validate_profile, validate_template_map

    backend = select_backend(backend)
    if backend == "agentenv" and not template:
        raise ValueError(
            "Explicit AgentENV backend requires a prebuilt BCP template"
        )
    if backend == "docker" and template is not None:
        raise ValueError(
            "Docker BCP profiles must not include AgentENV template aliases"
        )
    runtime = runtime_record(backend, runtime_evidence)
    rows = canonical_rows(tasks)
    url = urlsplit(service_url)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username
        or url.password
    ):
        raise ValueError("Explicit credential-free corpus-service URL required")
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Use a new run-owned BCP staging directory")
    output.mkdir(parents=True, mode=0o700)
    task_root = output / "tasks"
    for row in rows:
        tid = str(row["task_id"])
        directory = task_root / tid
        (directory / "environment").mkdir(parents=True)
        (directory / "tests").mkdir()
        (directory / "instruction.md").write_text(
            INSTRUCTION.format(question=row["question"].strip())
        )
        (directory / "task.toml").write_text(
            TOML.format(tid=tid, agent_timeout=7200.0)
        )
        (directory / "environment/Dockerfile").write_text(DOCKERFILE)
        if backend == "docker":
            (directory / "environment/docker-compose.yaml").write_text(COMPOSE)
        test = directory / "tests/test.sh"
        test.write_text(TEST_SH)
        test.chmod(0o755)
    if backend == "agentenv":
        (output / "templates.json").write_text(
            json.dumps({str(r["task_id"]): template for r in rows}, indent=2)
            + "\n"
        )
        validate_template_map(
            output / "templates.json", [str(r["task_id"]) for r in rows]
        )
    root = Path(__file__).resolve().parents[1]
    source = (
        Path(skill_source) if skill_source else root / "baselines/clm/bcp_skill"
    )
    skill = output / "bcp_skill"
    skill.mkdir()
    for name in (
        "SKILL.md",
        "_bcp_call.py",
        "search",
        "get_document",
        "finish",
    ):
        shutil.copy2(source / name, skill / name)
    helper = skill / "_bcp_call.py"
    text = helper.read_text()
    # Bind only the run-owned copy. Do not change the source policy or prompts.
    text, n = re.subn(
        r"^URL\s*=.*$",
        "URL = " + repr(service_url.rstrip("/")),
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n != 1:
        raise ValueError("Unknown BCP skill URL binding")
    helper.write_text(text)
    verify_skill(skill)
    _manifest(
        task_root,
        output / "tasks.manifest.json",
        "canonical830 CLM task construction; gold excluded",
        task_assets=True,
    )
    _manifest(
        skill,
        output / "skill.manifest.json",
        "CLM bcp_skill with run-owned explicit service binding",
    )
    profile = {
        "schema": 1,
        "benchmark": "bcp-clm",
        "harbor_version": "0.16.1",
        "backend": backend,
        "runtime": runtime,
        "tasks": "tasks",
        "task_manifest": "tasks.manifest.json",
        "owner": owner,
        "host_tasks": str(Path(tasks).resolve()),
        "host_tasks_sha256": (
            hashlib.sha256(Path(tasks).read_bytes()).hexdigest()
        ),
        "assets": {
            "harbor": {
                "path": str(Path(harbor_asset).resolve()),
                "manifest": str(Path(harbor_manifest).resolve()),
            },
            "bcp_skill": {
                "path": "bcp_skill",
                "manifest": "skill.manifest.json",
            },
        },
    }
    if backend == "agentenv":
        profile["template_map"] = "templates.json"
    profile_path = output / "profile.json"
    profile_path.write_text(json.dumps(profile, indent=2) + "\n")
    validate_profile(profile_path)
    return profile_path


def build_job(
    profile_path: Path,
    *,
    model: str,
    job_name: str,
    jobs_dir: Path,
    harbor_python: Path,
    actor_base_url: str,
    clm_source: Path | None = None,
    concurrency=830,
    backend: str | None = None,
    limit: int | None = None,
) -> dict:
    """Build the original CLM Harbor job for the selected BCP backend."""
    # Native resources are loaded after profile and checkout selection.
    # pylint: disable=import-outside-toplevel
    from harnesses.native.assets import validate_profile
    from harnesses.native.launch import MODELS
    # pylint: enable=import-outside-toplevel

    profile_path = Path(profile_path).resolve()
    profile = validate_profile(profile_path)
    if profile["benchmark"] != "bcp-clm" or model not in MODELS:
        raise ValueError("BCP CLM profile and Qwen3.6/3.8-27B required")
    backend = select_backend(backend, profile_backend=profile["backend"])
    if (
        not isinstance(concurrency, int)
        or isinstance(concurrency, bool)
        or concurrency < 1
        or concurrency > 830
    ):
        raise ValueError(
            "BCP concurrency must be in [1,830] with backend resource admission"
        )
    if limit is not None and (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= 830
    ):
        raise ValueError("BCP dataset limit must be in [1,830]")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", job_name) or job_name in (
        ".",
        "..",
    ):
        raise ValueError("Fresh owned Harbor job name required")
    if (Path(jobs_dir) / job_name).exists() or (
        Path(jobs_dir) / job_name
    ).is_symlink():
        raise ValueError(
            "Job output already exists; choose a fresh owned experiment"
        )
    model_url = urlsplit(actor_base_url)
    if (
        model_url.scheme not in ("http", "https")
        or not model_url.hostname
        or model_url.username
        or model_url.password
    ):
        raise ValueError(
            "Explicit credential-free actual model API base required"
        )
    base = profile_path.parent
    skill = (base / profile["assets"]["bcp_skill"]["path"]).resolve()
    kwargs = {
        "api_base": actor_base_url,
        "max_steps": 30,
        "temperature": 0,
        "top_p": 0.95,
        "max_tokens": 4096,
        "enable_thinking": False,
        "command_timeout": 120,
        "persistent_bash": True,
        "observation_max_chars": 60000,
        "context_budget_tokens": 28672,
        "context_budget_reserve_tokens": 2048,
        "nudge_ratios": "0.25,0.5,0.75",
        "persistent_nudge_ratio": 0.9,
        "max_num_retry_on_limit": 6,
        "retry_edit_margin_tokens": 2048,
        "finalize_nudge_turns": 3,
        "ctx_hint": "default",
        "task_template": "open_problems",
        "cost_metric": "flops",
        "flops_model_key": "27b",
        "skill_dirs": str(skill),
        "allow_edit_growth": "shrink",
        "emit_ctx_trajectory": True,
    }
    dataset = {"path": str((base / profile["tasks"]).resolve())}
    if limit is not None:
        dataset["n_tasks"] = limit
    environment = (
        {
            "type": "docker",
            "import_path": None,
            "kwargs": {},
            "force_build": False,
            "delete": True,
        }
        if backend == "docker"
        else {
            "import_path": "harnesses.native.agentenv16:ClmAgentEnv",
            "force_build": False,
            "delete": True,
        }
    )
    job = {
        "job_name": job_name,
        "jobs_dir": str(Path(jobs_dir).resolve()),
        "n_attempts": 1,
        "n_concurrent_trials": concurrency,
        "retry": {"max_retries": 0},
        "datasets": [dataset],
        "environment": environment,
        "agents": [
            {
                "import_path": "clm_harness.clm_agent.harness:ClmAgent",
                "model_name": "openai/" + model,
                "include_logs": [],
                "exclude_logs": [],
                "kwargs": kwargs,
            }
        ],
    }
    root = Path(__file__).resolve().parents[1]
    paths = [
        str(root),
        str((base / profile["assets"]["harbor"]["path"]).resolve()),
    ]
    if clm_source:
        paths.append(str(Path(clm_source).resolve() / "clm"))
    paths.append(os.environ.get("PYTHONPATH", ""))
    env = {
        "PYTHONPATH": os.pathsep.join(paths),
        "BCP_CLM_BACKEND": backend,
        "CLM_EDIT_GATE": "shrink",
        "OPENAI_BASE_URL": actor_base_url,
    }
    if backend == "agentenv":
        env.update(
            AGENTENV_OWNER=profile["owner"],
            AGENTENV_TEMPLATE_MAP=str(
                (base / profile["template_map"]).resolve()
            ),
        )
    return {
        "job": job,
        "environment": env,
        "argv_prefix": [
            str(Path(harbor_python).absolute()),
            "-m",
            "harbor.cli.main",
            "run",
        ],
        "evidence": {
            "profile": str(profile_path),
            "host_tasks": profile["host_tasks"],
            "host_tasks_sha256": profile["host_tasks_sha256"],
            "backend": backend,
            "runtime": profile.get("runtime"),
            "limit": limit,
        },
        "artifact_contract": [
            "agent/trajectory.json",
            "agent/usage.json",
            "agent/context_snapshots/turn-*.json",
            "verifier/answer.txt",
            "result.json",
        ],
        "host_grading_required": True,
    }


def convert_episodes(
    jobs: Path,
    tasks: Path,
    output: Path,
    *,
    model: str,
    expected_ids=None,
    require_complete=True,
) -> Path:
    """Deterministic conversion; canonical question/gold are joined ONLY here.

    The sandbox reward=0 is an answer-extraction sentinel, NOT the BCP score.
    Host judge must judge pred_answer against gold_answer after this conversion.
    """
    # Native resources are loaded after profile and checkout selection.
    # pylint: disable-next=import-outside-toplevel
    from harnesses.native.results import trajectory_files, trial_identity

    canonical = {str(row["task_id"]): row for row in canonical_rows(tasks)}
    selected = (
        set(canonical) if expected_ids is None else set(map(str, expected_ids))
    )
    if not selected <= canonical.keys():
        raise ValueError("Unknown BCP task IDs")
    episodes = {}
    for result_path in sorted(Path(jobs).rglob("result.json")):
        trial = result_path.parent
        if not (trial / "agent").is_dir():
            continue
        result = json.loads(result_path.read_text())
        tid = trial_identity(trial, result)
        if tid not in selected:
            raise ValueError(f"Native result not in experiment: {tid}")
        if tid in episodes:
            raise ValueError(
                f"Multiple attempts for {tid}; do not silently select latest"
            )
        files = trajectory_files(trial, "clm")
        usage_path = trial / "agent/usage.json"
        usage = json.loads(usage_path.read_text())
        answer_path = trial / "verifier/answer.txt"
        if not answer_path.is_file():
            raise ValueError(f"Native answer extraction missing: {answer_path}")
        answer = answer_path.read_text().strip()
        exception = result.get("exception_info") or {}
        kind, message = (
            exception.get("exception_type"),
            str(exception.get("exception_message") or ""),
        )
        agent_caused = kind == "AgentTimeoutError" or (
            kind == "RuntimeError" and "Command timed out" in message
        )
        task = canonical[tid]
        calls = usage.get("n_lm_calls")
        if not isinstance(calls, int) or calls < 0:
            raise ValueError(f"Missing all-call accounting: {usage_path}")
        episode = {
            "task_id": tid,
            "question": task["question"],
            "gold_answer": task["answer"],
            "pred_answer": answer or None,
            "submitted": bool(answer),
            "arm": "clm",
            "model": model + "+clm",
            "tools": False,
            "turns": calls,
            "tool_calls": int(usage.get("n_bash") or 0),
            "error": "abnormal" if kind and not agent_caused else None,
            "exception": kind,
            "trial_path": str(trial.resolve()),
            "trajectory_files": [str(p.resolve()) for p in files],
        }
        for key in (
            "n_lm_calls",
            "free_ctx_turns",
            "n_ctx_syncs_real",
            "n_nudges",
            "n_retry_on_limit",
            "prompt_tokens",
            "completion_tokens",
            "cached_tokens",
        ):
            episode[key] = usage.get(key, 0)
        episodes[tid] = episode
    if require_complete and set(episodes) != selected:
        raise ValueError(
            "Missing native BCP results; not a complete experiment"
        )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        for tid in sorted(episodes):
            handle.write(json.dumps(episodes[tid], ensure_ascii=False) + "\n")
    return output


def main():
    """Prepare native BCP CLM tasks or build a job from an explicit profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser(
        "prepare", help="create actual BCP CLM tasks, skills and native profile"
    )
    for name in ("tasks", "output", "harbor-asset", "harbor-manifest"):
        prepare.add_argument("--" + name, type=Path, required=True)
    for name in ("service-url", "owner"):
        prepare.add_argument("--" + name, required=True)
    prepare.add_argument(
        "--backend",
        choices=("docker", "agentenv"),
        help="BCP_CLM_BACKEND or original docker default",
    )
    prepare.add_argument(
        "--template", help="required only for explicit AgentENV backend"
    )
    prepare.add_argument(
        "--runtime-evidence",
        type=Path,
        help=(
            "existing read-only evidence, recipe, or site JSON; no API "
            "inspection"
        ),
    )
    convert = sub.add_parser(
        "convert", help="host-only native answer/usage to canonical episodes"
    )
    for name in ("jobs", "tasks", "output"):
        convert.add_argument("--" + name, type=Path, required=True)
    convert.add_argument(
        "--model", choices=("Qwen3.6-27B", "Qwen3.8-27B"), required=True
    )
    job = sub.add_parser(
        "job", help="construct an actual one-attempt BCP CLM Harbor job"
    )
    for name in ("profile", "jobs-dir", "harbor-python", "output"):
        job.add_argument("--" + name, type=Path, required=True)
    job.add_argument("--clm-source", type=Path)
    job.add_argument(
        "--model", choices=("Qwen3.6-27B", "Qwen3.8-27B"), required=True
    )
    job.add_argument("--job-name", required=True)
    job.add_argument("--actor-base-url", required=True)
    job.add_argument("--concurrency", type=int, default=830)
    job.add_argument(
        "--backend",
        choices=("docker", "agentenv"),
        help="must match staged engine",
    )
    job.add_argument(
        "--limit",
        type=int,
        help="Harbor DatasetConfig.n_tasks; canonical profile remains all830",
    )
    args = vars(parser.parse_args())
    action = args.pop("action")
    if action == "job":
        args["profile_path"] = args.pop("profile")
        output = args.pop("output")
        plan = build_job(**args)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x") as handle:
            json.dump(plan["job"], handle, indent=2)
            handle.write("\n")
        plan["argv"] = [*plan["argv_prefix"], "--config", str(output.resolve())]
        print(json.dumps(plan, indent=2))
    else:
        print(
            stage_tasks(**args)
            if action == "prepare"
            else convert_episodes(**args)
        )


if __name__ == "__main__":
    main()
