"""Offline native tests: never import a real sandbox SDK or launch a benchmark."""

import asyncio
import hashlib
import importlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests.engine.helpers import run_async

ROOT = Path(__file__).resolve().parents[1]
from harnesses.native.assets import (
    digest_tree,
    validate_connection,
    validate_tasks,
    validate_template_map,
    verify_manifest,
)
from harnesses.native.uploads import VerifiedUploads


class TestAsset:

    def test_help_without_optional_dependencies(self):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "benchmarks")}
        for command in (
            [
                sys.executable,
                "-S",
                str(ROOT / "scripts/prepare_native.py"),
                "--help",
            ],
            [
                sys.executable,
                "-S",
                str(ROOT / "scripts/check_native.py"),
                "--help",
            ],
            [sys.executable, "-S", "-m", "harnesses.qwenclawbench", "--help"],
            [
                sys.executable,
                "-S",
                "-m",
                "harnesses.qwenclawbench.convert",
                "--help",
            ],
            [sys.executable, "-S", "-m", "harnesses.native.launch", "--help"],
            [sys.executable, "-S", "-m", "harnesses.bcp_clm", "--help"],
        ):
            result = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert result.returncode == 0, result.stderr
            assert "usage:" in result.stdout

    def test_explicit_connection(self):
        with pytest.raises(ValueError):
            validate_connection({})
        env = {
            "E2B_API_URL": "https://example.org",
            "E2B_SANDBOX_URL": "https://sandbox.example.org",
            "E2B_API_KEY": "test-only",
            "AGENTENV_OWNER": "release-test",
        }
        validate_connection(env)
        env["E2B_API_URL"] = "https://user:pass@example.org"
        with pytest.raises(ValueError):
            validate_connection(env)

    def test_manifest_and_symlink_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "asset"
            root.mkdir()
            (root / "file").write_text("content")
            manifest = Path(td) / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "source": "test",
                        "license": "MIT",
                        "files": digest_tree(root),
                    }
                )
            )
            verify_manifest(root, manifest)
            (root / "file").write_text("changed")
            with pytest.raises(ValueError):
                verify_manifest(root, manifest)
            (root / "link").symlink_to(root / "file")
            with pytest.raises(ValueError):
                digest_tree(root)

    def test_private_material_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".env").write_text("test")
            with pytest.raises(ValueError):
                digest_tree(root)
            (root / ".env").unlink()
            (root / "settings.json").write_text('"' + "sk-" + "a" * 32 + '"')
            with pytest.raises(ValueError):
                digest_tree(root)

    def test_explicit_template_coverage(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "map.json"
            path.write_text('{"task-a":"shared-verified-template"}')
            validate_template_map(path, ["task-a"])
            with pytest.raises(ValueError):
                validate_template_map(path, ["task-a", "task-b"])

    def test_task_schema_count_and_actor_boundary(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            task = root / "task-a"
            (task / "environment").mkdir(parents=True)
            (task / "tests").mkdir()
            (task / "instruction.md").write_text("Do the task")
            (task / "tests/test.sh").write_text("true")
            (task / "task.toml").write_text(
                'schema_version="1.1"\n[agent]\n[verifier]\n[environment]\n'
            )
            assert validate_tasks(root, "terminal-bench", expected_count=1) == [
                "task-a"
            ]
            with pytest.raises(ValueError):
                validate_tasks(root, "terminal-bench")
            (task / "environment/tests").mkdir()
            with pytest.raises(ValueError):
                validate_tasks(root, "terminal-bench", expected_count=1)

    def test_modified_dependency_export_and_profile_integrity(self):
        from harnesses.native.assets import validate_profile
        from harnesses.native.sources import import_dependencies

        inventory = json.loads(
            (
                ROOT / "benchmarks/configs/provenance/native_sources.json"
            ).read_text()
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sources = self._dependency_sources(
                root, inventory, ("harbor", "mini_swe", "offline_bundle")
            )
            changed = sources["harbor"] / "src/harbor/agents/base.py"
            changed.write_text("# locally maintained Harbor adapter\n")
            exported = import_dependencies(
                root / "export",
                harbor_source=sources["harbor"],
                mini_swe_source=sources["mini_swe"],
                offline_bundle=sources["offline_bundle"],
            )
            staged = (
                Path(exported["assets"]["harbor"]["path"])
                / "src/harbor/agents/base.py"
            )
            assert staged.read_bytes() == changed.read_bytes()
            tasks = root / "tasks"
            for i in range(89):
                task = tasks / f"task-{i}"
                (task / "environment").mkdir(parents=True)
                (task / "tests").mkdir()
                (task / "instruction.md").write_text(
                    "Complete the fixture task"
                )
                (task / "tests/test.sh").write_text("true\n")
                (task / "task.toml").write_text(
                    'schema_version="1.1"\n[agent]\n[verifier]\n[environment]\n'
                )
            task_manifest = root / "tasks.manifest.json"
            task_manifest.write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "source": "fixture",
                        "license": "MIT",
                        "files": digest_tree(tasks),
                    }
                )
            )
            templates = root / "templates.json"
            templates.write_text(
                json.dumps({f"task-{i}": "fixture-template" for i in range(89)})
            )
            profile = {
                "schema": 1,
                "benchmark": "terminal-bench",
                "tasks": "tasks",
                "task_manifest": task_manifest.name,
                "template_map": templates.name,
                "owner": "test",
                "assets": exported["assets"],
            }
            path = root / "profile.json"
            path.write_text(json.dumps(profile))
            validate_profile(path)
            staged.write_text("# modified after staging\n")
            with pytest.raises(ValueError, match="digest manifest mismatch"):
                validate_profile(path)
            manifest_path = Path(exported["assets"]["harbor"]["manifest"])
            manifest = json.loads(manifest_path.read_text())
            manifest["files"] = digest_tree(staged.parents[3])
            manifest_path.write_text(json.dumps(manifest))
            validate_profile(path)
            for name, relative, replacement in (
                ("harbor", "pyproject.toml", '[project]\nversion="0.19.0"\n'),
                (
                    "mini_swe",
                    "src/minisweagent/__init__.py",
                    '__version__ = "2.4.5"\n',
                ),
            ):
                asset_root = Path(exported["assets"][name]["path"])
                target = asset_root / relative
                saved = target.read_text()
                target.write_text(replacement)
                mp = Path(exported["assets"][name]["manifest"])
                content = json.loads(mp.read_text())
                content["files"] = digest_tree(asset_root)
                mp.write_text(json.dumps(content))
                with pytest.raises(ValueError, match="required"):
                    validate_profile(path)
                target.write_text(saved)
                content["files"] = digest_tree(asset_root)
                mp.write_text(json.dumps(content))
            staged.unlink()
            manifest["files"] = digest_tree(staged.parents[3])
            manifest_path.write_text(json.dumps(manifest))
            with pytest.raises(ValueError, match="required file missing"):
                validate_profile(path)

    @staticmethod
    def _dependency_sources(root, inventory, names):
        sources = {}
        for name in names:
            source = root / (name + "-source")
            for relative in inventory["external_required_files"][name]:
                path = source / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# fixture dependency file\n")
            if name in {"harbor", "mini_swe"}:
                project = (
                    '[project]\nversion="0.20.0"\n'
                    if name == "harbor"
                    else '[project]\ndynamic=["version"]\n'
                )
                (source / "pyproject.toml").write_text(project)
                if name == "mini_swe":
                    (source / "src/minisweagent/__init__.py").write_text(
                        '__version__ = "2.4.6"\n'
                    )
            if name == "harbor16":
                (source / "harbor-0.16.1.dist-info/METADATA").write_text(
                    "Name: harbor\nVersion: 0.16.1\n"
                )
            sources[name] = source
        return sources

    def test_harbor16_export_requires_version_and_complete_layout(self):
        from harnesses.native.sources import import_dependencies

        inventory = json.loads(
            (
                ROOT / "benchmarks/configs/provenance/native_sources.json"
            ).read_text()
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = self._dependency_sources(root, inventory, ("harbor16",))[
                "harbor16"
            ]
            (source / "harbor/__init__.py").write_text(
                "# local source change\n"
            )
            exported = import_dependencies(
                root / "export", harbor_source=source, harbor_version="0.16.1"
            )
            verify_manifest(
                Path(exported["assets"]["harbor"]["path"]),
                Path(exported["assets"]["harbor"]["manifest"]),
            )
            metadata = source / "harbor-0.16.1.dist-info/METADATA"
            metadata.write_text("Name: harbor\nVersion: 0.20.0\n")
            with pytest.raises(
                ValueError, match="0.16.1 package export required"
            ):
                import_dependencies(
                    root / "bad-version",
                    harbor_source=source,
                    harbor_version="0.16.1",
                )
            assert not (root / "bad-version").exists()
            metadata.write_text("Name: harbor\nVersion: 0.16.1\n")
            (source / "harbor/__init__.py").unlink()
            with pytest.raises(ValueError, match="required file missing"):
                import_dependencies(
                    root / "missing-file",
                    harbor_source=source,
                    harbor_version="0.16.1",
                )
            assert not (root / "missing-file").exists()


class MockParent:
    corrupt = False

    async def upload_file(self, source, target):
        data = Path(source).read_bytes()
        Path(target).write_bytes(b"x" * len(data) if self.corrupt else data)


class MockEnvironment(VerifiedUploads, MockParent):
    logger = logging.getLogger("offline-upload-test")

    def __init__(self):

        async def write(path, data):
            Path(path).write_bytes(data)

        self._sandbox = SimpleNamespace(files=SimpleNamespace(write=write))

    async def exec(self, command, **kwargs):
        result = await asyncio.to_thread(
            subprocess.run,
            command,
            shell=True,
            capture_output=True,
            text=True,
            check=False,
        )
        return SimpleNamespace(
            return_code=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )


class TestUpload:

    @run_async
    async def test_small_upload_verifies_content_not_only_size(self):
        with tempfile.TemporaryDirectory() as td:
            source, target = (Path(td) / "source", Path(td) / "target")
            source.write_bytes(b"correct")
            environment = MockEnvironment()
            await environment.upload_file(source, target)
            assert source.read_bytes() == target.read_bytes()
            environment.corrupt = True
            with pytest.raises(RuntimeError):
                await environment.upload_file(source, target)

    @run_async
    async def test_chunked_upload(self):
        with tempfile.TemporaryDirectory() as td:
            source, target = (Path(td) / "source", Path(td) / "target")
            source.write_bytes(b"abc" * 400000)
            await MockEnvironment().upload_file(source, target)
            assert (
                hashlib.sha256(source.read_bytes()).digest()
                == hashlib.sha256(target.read_bytes()).digest()
            )


class TestAgentEnv:

    @run_async
    async def test_prebuilt_only_and_verifier_boundary_with_fake_harbor(self):

        class E2BEnvironment:

            async def start(self, force_build):
                self.started = not force_build

            async def stop(self, delete):
                self.deleted = delete

        harbor = types.ModuleType("harbor.environments.e2b")
        harbor.E2BEnvironment = E2BEnvironment
        with patch.dict(sys.modules, {"harbor.environments.e2b": harbor}):
            sys.modules.pop("harnesses.native.agentenv", None)
            try:
                module = importlib.import_module("harnesses.native.agentenv")
                environment = object.__new__(module.AgentEnvEnvironment)
                with tempfile.TemporaryDirectory() as td:
                    environment.environment_dir = td

                    async def success(command, **kwargs):
                        assert command == "rm -rf /tests"
                        return SimpleNamespace(return_code=0)

                    environment.exec = success
                    await environment.start(False)
                    assert environment.started
                    with pytest.raises(ValueError):
                        await environment.start(True)

                    async def fail(command, **kwargs):
                        return SimpleNamespace(return_code=1)

                    environment.exec = fail
                    with pytest.raises(RuntimeError):
                        await environment.start(False)
                    assert environment.deleted
                    environment._template_name = "mock-missing"
                    with pytest.raises(RuntimeError):
                        await environment._create_template()
            finally:
                sys.modules.pop("harnesses.native.agentenv", None)


class TestQcTransport:

    def test_qc_import_and_chunk_transport_with_fake_sdk(
        self, monkeypatch, tmp_path
    ):
        from harnesses.qwenclawbench.settings import QwenClawSettings

        e2b = types.ModuleType("e2b")
        e2b.Sandbox = SimpleNamespace(
            create=lambda **kwargs: pytest.fail("SDK create called")
        )
        errors = types.ModuleType("e2b.sandbox.commands.command_handle")
        errors.CommandExitException = type(
            "CommandExitException", (Exception,), {}
        )
        transport = types.ModuleType("lib_docker")
        grader = types.ModuleType("lib_grading")
        grader._load_openclaw_env = lambda **kwargs: {}
        official = types.ModuleType("benchmark")
        official.main = lambda: pytest.fail("benchmark started")
        variables = {
            "E2B_API_URL": "https://example.org",
            "E2B_SANDBOX_URL": "https://sandbox.example.org",
            "E2B_API_KEY": "mock",
            "AGENTENV_OWNER": "test-owner",
        }
        settings = QwenClawSettings(
            model="Qwen3.8-27B",
            provider="mock",
            policy="acm",
            run_name="offline-transport",
            base_url="https://model.example.invalid/v1",
            openclaw_home=tmp_path / "openclaw",
            runtime_environment=tmp_path / "runtime.env",
            template="fixture-template",
            owner="test-owner",
        )
        module_name = "harnesses.qwenclawbench.runner"
        spec = importlib.util.spec_from_file_location(
            module_name, ROOT / "benchmarks/harnesses/qwenclawbench/runner.py"
        )
        module = importlib.util.module_from_spec(spec)
        module.NATIVE_SETTINGS = settings
        monkeypatch.setattr(sys, "path", list(sys.path))
        with (
            patch.dict("os.environ", variables),
            patch.dict(
                sys.modules,
                {
                    "e2b": e2b,
                    "e2b.sandbox.commands.command_handle": errors,
                    "lib_docker": transport,
                    "lib_grading": grader,
                    "benchmark": official,
                    module_name: module,
                },
            ),
        ):
            spec.loader.exec_module(module)
            assert module.SETTINGS is settings
            assert transport.DockerContainer is module.AgentEnvContainer
            container = module.AgentEnvContainer("offline-test")

            def execute(cmd, **kwargs):
                return subprocess.run(
                    cmd, capture_output=True, text=True, check=False
                )

            container.exec = execute

            class Files:

                def write(self, target, data, **kwargs):
                    Path(target).write_bytes(data)

            kills = []
            container.sandbox = SimpleNamespace(
                files=Files(), kill=lambda: kills.append(True)
            )
            with tempfile.TemporaryDirectory() as td:
                target = Path(td) / "target"
                payload = b"native" * 200000
                container._put(payload, str(target))
                assert target.read_bytes() == payload
            module._owned_containers.add(container)
            assert module.cleanup_owned() == 1
            assert kills == [True]
            assert container.sandbox is None


class TestNativeLauncher:

    def test_mini_sampling_copy_has_no_prompt_change_or_embedded_key(self):
        from harnesses.native.launch import _mini_config

        config = {
            "agent": {"step_limit": 100, "system_template": "unchanged prompt"},
            "model": {
                "model_kwargs": {
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "max_tokens": 32768,
                }
            },
        }
        fake_yaml = types.ModuleType("yaml")
        fake_yaml.safe_load = lambda text: config
        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict(sys.modules, {"yaml": fake_yaml}),
        ):
            path = Path(td) / "native.yaml"
            path.write_text("mock parsed config")
            selected = _mini_config(path)
            assert selected["agent"]["system_template"] == "unchanged prompt"
            assert "extra_body" not in config["model"]["model_kwargs"]
            assert selected["model"]["model_kwargs"]["extra_body"][
                "chat_template_kwargs"
            ]["enable_thinking"]
            config["model"]["model_kwargs"]["api_key"] = "must-not-persist"
            with pytest.raises(ValueError):
                _mini_config(path)

    def test_custom_native_model_settings_are_preserved(self):
        from harnesses.native.launch import _mini_config

        config = {
            "agent": {"step_limit": 12},
            "model": {
                "model_kwargs": {
                    "temperature": 0.2,
                    "top_p": 0.8,
                    "max_tokens": 2048,
                    "extra_body": {
                        "chat_template_kwargs": {"enable_thinking": False}
                    },
                }
            },
        }
        fake_yaml = types.ModuleType("yaml")
        fake_yaml.safe_load = lambda text: config
        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict(sys.modules, {"yaml": fake_yaml}),
        ):
            path = Path(td) / "native.yaml"
            path.write_text("custom settings")
            assert _mini_config(path) == config

    def test_official_qc_cli_rejects_installed_actor_substitution(self):
        command = [
            sys.executable,
            "-S",
            "-m",
            "harnesses.qwenclawbench",
            "--profile",
            "/not-read",
            "--model",
            "Qwen3.8-27B",
            "--policy",
            "acm",
            "--run-name",
            "not-launched",
            "--provider",
            "test",
            "--base-url",
            "https://model.example/v1",
            "--openclaw-home",
            "/not-read",
            "--runtime-env",
            "/not-read",
        ]
        result = subprocess.run(
            command,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT / "benchmarks")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 2
        assert "actual Harbor-installed actors" in result.stderr

    def test_installed_qc_actor_never_substituted_and_attempts_one(self):
        from harnesses.native.launch import AGENTS, build_installed_job

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            profile_path = root / "profile.json"
            profile = {
                "benchmark": "qwenclawbench",
                "owner": "test",
                "tasks": "tasks",
                "template_map": "templates.json",
                "task_manifest": "manifest.json",
                "assets": {
                    "harbor": {"path": "harbor"},
                    "mini_swe": {"path": "mini"},
                    "offline_bundle": {"path": "bundle"},
                },
            }
            payload = root / "payload"
            payload.mkdir()
            (payload / "controller.py").write_text("# controller payload mock")
            bundle = root / "spell.tar"
            bundle.write_bytes(b"mock")
            interpreter = root / "venv/bin/python"
            interpreter.parent.mkdir(parents=True)
            interpreter.symlink_to(sys.executable)
            for policy in ("acm", "spell", "clm"):
                selected = dict(
                    profile,
                    harbor_version="0.16.1" if policy == "clm" else "0.20.0",
                )
                with (
                    patch(
                        "harnesses.native.assets.validate_profile",
                        return_value=selected,
                    ),
                    patch(
                        "harnesses.native.launch.load_mini_swe_config",
                        return_value={"agent": {"step_limit": 100}},
                    ),
                ):
                    plan = build_installed_job(
                        profile_path,
                        policy=policy,
                        model="Qwen3.8-27B",
                        job_name="one",
                        jobs_dir=root / "results",
                        harbor_python=root / "venv/bin/python",
                        actor_base_url="https://model.example/v1",
                        method_config=root / "native.yaml",
                        policy_payload=payload,
                        spell_bundle=bundle,
                        shim=root,
                    )
                job = plan["job"]
                assert plan["argv_prefix"][0] == str(interpreter.absolute())
                assert plan["argv_prefix"][0] != str(interpreter.resolve())
                assert job["n_attempts"] == 1
                assert job["n_concurrent_trials"] == 100
                assert job["agents"][0]["import_path"] == AGENTS[policy]
                assert "import_path" not in job["verifier"]
                assert job["verifier"]["env"]["JUDGE_MODEL"] == "${JUDGE_MODEL}"
                assert job["datasets"] == [{"path": str(root / "tasks")}]
                assert "qwenclawbench.runner" not in " ".join(
                    plan["argv_prefix"]
                )
                if policy != "acm":
                    kw = job["agents"][0]["kwargs"]
                    assert kw["max_tokens"] == 32768
                    assert kw["enable_thinking"]
                    assert kw.get("max_steps", kw.get("depth")) == 100
                else:
                    assert "max_tokens" not in job["agents"][0]["kwargs"]

    def test_qc_profile_requires_original_grader_not_substitute(self):
        import shutil

        from harnesses.native.assets import validate_tasks
        from harnesses.qwenclawbench.convert import TEST_SH

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            task = root / "task_id"
            (task / "environment").mkdir(parents=True)
            tests = task / "tests"
            tests.mkdir()
            (task / "instruction.md").write_text("QC instruction fixture")
            (task / "task.toml").write_text(
                'schema_version="1.1"\n[agent]\n[verifier]\n[environment]\n'
            )
            source = ROOT / "benchmarks/harnesses/qwenclawbench"
            for name in ("lib_grading.py", "lib_agent.py", "lib_tasks.py"):
                shutil.copy2(source / "upstream" / name, tests / name)
            for name in ("qc_grade.py", "to_openclaw.py", "mini_edn.py"):
                shutil.copy2(source / "grader" / name, tests / name)
            (tests / "task.json").write_text(
                json.dumps(
                    {
                        "task_id": "task_id",
                        "workspace_files": [
                            {
                                "path": "tests/test_public.py",
                                "content": "# original project test fixture",
                            }
                        ],
                    }
                )
            )
            (task / "environment/workspace/tests").mkdir(parents=True)
            (task / "environment/workspace/tests/test_public.py").write_text(
                "# original project test fixture"
            )
            (tests / "test.sh").write_text(TEST_SH)
            assert validate_tasks(root, "qwenclawbench", expected_count=1) == [
                "task_id"
            ]
            from harnesses.native.assets import digest_tree, verify_qc_workspace

            verify_qc_workspace(task, root / "original-dataset")
            digest_tree(root, task_assets=True)
            leaked = task / "environment/workspace/extra-gold.txt"
            leaked.write_text("must not enter actor")
            with pytest.raises(ValueError):
                verify_qc_workspace(task, root / "original-dataset")
            leaked.unlink()
            (tests / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt")
            with pytest.raises(ValueError):
                validate_tasks(root, "qwenclawbench", expected_count=1)

    def test_native_grade_preserves_score_on_actor_exception(self):
        from harnesses.native.results import extract_native_results

        with tempfile.TemporaryDirectory() as td:
            trial = Path(td) / "full-id__trial"
            (trial / "agent").mkdir(parents=True)
            (trial / "verifier").mkdir()
            (trial / "result.json").write_text(
                json.dumps(
                    {
                        "task_name": "qwenclawbench/full-id",
                        "exception_info": {
                            "exception_type": "AgentTimeoutError"
                        },
                    }
                )
            )
            (trial / "agent/mini-swe-agent.trajectory.json").write_text(
                '{"messages": [{"role": "assistant"}]}'
            )
            (trial / "agent/trajectory.json").write_text('{"steps": [1]}')
            (trial / "verifier/reward.txt").write_text("0.75")
            (trial / "verifier/grading.json").write_text('{"score": 0.75}')
            (trial / "verifier/transcript.json").write_text(
                '[{"message": {"role": "assistant"}}]'
            )
            result = extract_native_results(
                Path(td), "qwenclawbench", "acm", expected_ids=["full-id"]
            )[0]
            assert result["score"] == 0.75
            assert result["trajectory_complete"]
            assert (
                result["actor_exception"]["exception_type"]
                == "AgentTimeoutError"
            )
            (trial / "agent/trajectory.json").unlink()
            with pytest.raises(ValueError):
                extract_native_results(Path(td), "qwenclawbench", "acm")


class TestHarborJobSchema:

    def test_docker_job_schema_with_installed_harbor(self):
        from harbor.environments.definition import (
            should_use_prebuilt_docker_image,
        )
        from harbor.models.job.config import JobConfig

        from harnesses import bcp_clm

        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict("os.environ", {"BCP_CLM_BACKEND": "docker"}),
        ):
            root = Path(td)
            profile = {
                "benchmark": "bcp-clm",
                "backend": "docker",
                "owner": "owned-test",
                "tasks": "tasks",
                "host_tasks": "host-only.jsonl",
                "host_tasks_sha256": "0" * 64,
                "assets": {
                    "harbor": {"path": "harbor16"},
                    "bcp_skill": {"path": "skill"},
                },
            }
            with patch(
                "harnesses.native.assets.validate_profile", return_value=profile
            ):
                plan = bcp_clm.build_job(
                    root / "profile.json",
                    backend="docker",
                    model="Qwen3.8-27B",
                    job_name="schema-only",
                    jobs_dir=root / "not-launched",
                    harbor_python=Path(sys.executable),
                    actor_base_url="http://localhost:8700/v1",
                    limit=7,
                    concurrency=2,
                )
            parsed = JobConfig.model_validate(plan["job"])
            assert parsed.environment.type.value == "docker"
            assert parsed.environment.import_path is None
            assert parsed.environment.kwargs == {}
            assert not parsed.environment.force_build
            assert parsed.n_attempts == 1
            assert parsed.datasets[0].n_tasks == 7
            assert parsed.agents[0].kwargs["context_budget_tokens"] == 28672
            environment = root / "source-only"
            environment.mkdir()
            (environment / "Dockerfile").write_text(bcp_clm.DOCKERFILE)
            assert should_use_prebuilt_docker_image(
                environment, docker_image="python:3.13-slim", force_build=False
            )


class TestBcpClm:

    def test_backend_selection_is_explicit_and_tb_qc_stay_agentenv(self):
        from harnesses.bcp_clm import select_backend

        with patch.dict("os.environ", {}, clear=True):
            assert select_backend() == "docker"
        with patch.dict("os.environ", {"BCP_CLM_BACKEND": "agentenv"}):
            assert select_backend() == "agentenv"
            assert select_backend("docker") == "docker"
            with pytest.raises(ValueError):
                select_backend(profile_backend="docker")
        with pytest.raises(ValueError):
            select_backend("dind")
        from harnesses import bcp_clm

        with pytest.raises(ValueError, match="requires a prebuilt"):
            bcp_clm.stage_tasks(
                Path("/not-read"),
                Path("/not-created"),
                backend="agentenv",
                service_url="http://localhost:18490",
                owner="test",
                harbor_asset=Path("/not-read"),
                harbor_manifest=Path("/not-read"),
            )
        with pytest.raises(ValueError, match="must not include"):
            bcp_clm.stage_tasks(
                Path("/not-read"),
                Path("/not-created"),
                backend="docker",
                template="must-not-be-used",
                service_url="http://localhost:18490",
                owner="test",
                harbor_asset=Path("/not-read"),
                harbor_manifest=Path("/not-read"),
            )
        from harnesses.native.assets import validate_profile

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "profile.json"
            for benchmark in ("terminal-bench", "qwenclawbench"):
                path.write_text(
                    json.dumps(
                        {
                            "schema": 1,
                            "benchmark": benchmark,
                            "backend": "docker",
                            "tasks": "not-read",
                            "task_manifest": "not-read",
                            "owner": "test",
                            "assets": {},
                        }
                    )
                )
                with pytest.raises(ValueError, match="require AgentENV"):
                    validate_profile(path)

    def test_bcp_profile_checks_current_runtime_and_staged_content(self):
        from harnesses import bcp_clm
        from harnesses.native.assets import validate_profile
        from harnesses.native.sources import import_dependencies

        inventory = json.loads(
            (
                ROOT / "benchmarks/configs/provenance/native_sources.json"
            ).read_text()
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = TestAsset._dependency_sources(
                root, inventory, ("harbor16",)
            )["harbor16"]
            exported = import_dependencies(
                root / "dependencies",
                harbor_source=source,
                harbor_version="0.16.1",
            )
            canonical = root / "canonical.jsonl"
            rows = [
                {
                    "task_id": str(i),
                    "question": f"Question {i}?",
                    "answer": f"GOLD_{i}",
                    "domain": "browsecomp_plus",
                }
                for i in range(830)
            ]
            canonical.write_text(
                "".join(json.dumps(row) + "\n" for row in rows)
            )
            expected = hashlib.sha256(
                json.dumps(
                    rows,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            harbor = exported["assets"]["harbor"]
            with patch(
                "harnesses.bcp_clm._expected_core_digest", return_value=expected
            ):
                path = bcp_clm.stage_tasks(
                    canonical,
                    root / "stage",
                    backend="docker",
                    service_url="http://localhost:18490",
                    owner="test",
                    harbor_asset=Path(harbor["path"]),
                    harbor_manifest=Path(harbor["manifest"]),
                )
                data = json.loads(path.read_text())
                assert set(data["runtime"]) == {
                    "backend",
                    "engine",
                    "image_reference",
                    "host_network",
                    "source_dockerfile_sha256",
                    "source_compose_sha256",
                }
                data["runtime"]["observed_current"] = {
                    "image_config_digest": "sha256:" + "1" * 64
                }
                path.write_text(json.dumps(data))
                validate_profile(path)
                for key, value in (
                    ("image_reference", "python:other"),
                    ("host_network", False),
                    ("engine", "other:Backend"),
                ):
                    old = data["runtime"][key]
                    data["runtime"][key] = value
                    path.write_text(json.dumps(data))
                    with pytest.raises(ValueError):
                        validate_profile(path)
                    data["runtime"][key] = old
                path.write_text(json.dumps(data))
                (path.parent / "tasks/0/environment/Dockerfile").write_text(
                    "FROM python:other\n"
                )
                with pytest.raises(
                    ValueError, match="digest manifest mismatch"
                ):
                    validate_profile(path)

    def test_runtime_observations_copy_only_image_identifiers(self):
        from harnesses.bcp_clm import runtime_record

        with tempfile.TemporaryDirectory() as td:
            evidence = Path(td) / "site.json"
            evidence.write_text(
                json.dumps(
                    {
                        "api_key": "MUST_NOT_COPY",
                        "bcp_clm": {
                            "python313": {
                                "Id": "sha256:" + "a" * 64,
                                "Cmd": ["MUST_NOT_COPY"],
                                "RepoDigests": ["MUST_NOT_COPY"],
                                "Os": "MUST_NOT_COPY",
                            },
                            "daemon": {"Version": "MUST_NOT_COPY"},
                        },
                    }
                )
            )
            record = runtime_record("docker", evidence)
            assert record["observed_current"] == {
                "image_config_digest": "sha256:" + "a" * 64
            }
            assert "MUST_NOT_COPY" not in json.dumps(record)
            evidence.write_text(
                json.dumps({"daemon_image_config_digest": "MUST_NOT_COPY"})
            )
            with pytest.raises(ValueError, match="Invalid BCP image digest"):
                runtime_record("docker", evidence)

    def test_original_docker_stage_no_e2b_and_symlink_interpreter(self):
        import io
        import runpy
        from contextlib import redirect_stdout

        from harnesses import bcp_clm
        from harnesses.native.assets import digest_tree

        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict("os.environ", {}, clear=True),
        ):
            root = Path(td)
            canonical = root / "tasks830.jsonl"
            rows = [
                {
                    "task_id": str(i),
                    "question": f"Fixture question {i}?",
                    "answer": f"HOST_ONLY_{i}",
                    "domain": "browsecomp_plus",
                }
                for i in range(830)
            ]
            canonical.write_text(
                "".join(json.dumps(row) + "\n" for row in rows)
            )
            expected = hashlib.sha256(
                json.dumps(
                    rows,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            harbor = root / "harbor16"
            harbor.mkdir()
            (harbor / "source.txt").write_text("mock group package")
            manifest = root / "harbor.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "source": "mock",
                        "license": "Apache-2.0",
                        "files": digest_tree(harbor),
                    }
                )
            )
            evidence = root / "site.json"
            evidence.write_text(
                json.dumps(
                    {
                        "api_key": "MUST_NOT_COPY",
                        "bcp_clm": {
                            "daemon_cached_original_tag": "python:3.13-slim",
                            "daemon_image_config_digest": "sha256:" + "1" * 64,
                            "base_platform_manifest": "sha256:" + "2" * 64,
                        },
                    }
                )
            )

            def load_profile(path):
                return json.loads(Path(path).read_text())

            interpreter = root / "venv/bin/python"
            interpreter.parent.mkdir(parents=True)
            interpreter.symlink_to(sys.executable)
            with (
                patch(
                    "harnesses.bcp_clm._expected_core_digest",
                    return_value=expected,
                ),
                patch(
                    "harnesses.native.assets.validate_profile",
                    side_effect=load_profile,
                ),
                patch(
                    "harnesses.native.assets.validate_connection",
                    side_effect=AssertionError("Docker must not request E2B"),
                ) as connection,
            ):
                profile_path = bcp_clm.stage_tasks(
                    canonical,
                    root / "docker-stage",
                    service_url="http://localhost:18490",
                    owner="owned-job",
                    harbor_asset=harbor,
                    harbor_manifest=manifest,
                    runtime_evidence=evidence,
                )
                profile = load_profile(profile_path)
                assert profile["backend"] == "docker"
                assert "template_map" not in profile
                assert not (profile_path.parent / "templates.json").exists()
                assert "MUST_NOT_COPY" not in json.dumps(profile)
                assert (
                    profile["runtime"]["image_reference"] == "python:3.13-slim"
                )
                assert profile["runtime"]["host_network"] == True
                assert (
                    profile["runtime"]["observed_current"][
                        "image_config_digest"
                    ]
                    == "sha256:" + "1" * 64
                )
                for task in (profile_path.parent / "tasks").iterdir():
                    assert (
                        task / "environment/Dockerfile"
                    ).read_bytes() == b"FROM python:3.13-slim\nWORKDIR /app\n"
                    assert (
                        task / "environment/docker-compose.yaml"
                    ).read_text() == bcp_clm.COMPOSE
                plan = bcp_clm.build_job(
                    profile_path,
                    model="Qwen3.6-27B",
                    job_name="fresh-a",
                    jobs_dir=root / "results",
                    harbor_python=interpreter,
                    actor_base_url="http://127.0.0.1:8700/v1",
                    limit=1,
                )
                assert plan["job"]["environment"] == {
                    "type": "docker",
                    "import_path": None,
                    "kwargs": {},
                    "force_build": False,
                    "delete": True,
                }
                assert plan["job"]["datasets"][0]["n_tasks"] == 1
                assert plan["job"]["n_attempts"] == 1
                assert plan["argv_prefix"][0] == str(interpreter.absolute())
                assert plan["argv_prefix"][0] != str(interpreter.resolve())
                assert "AGENTENV_TEMPLATE_MAP" not in plan["environment"]
                assert "AGENTENV_OWNER" not in plan["environment"]
                with (
                    redirect_stdout(io.StringIO()),
                    patch.object(
                        sys,
                        "argv",
                        [
                            "prepare_native",
                            "--profile",
                            str(profile_path),
                            "--output",
                            str(root / "copied"),
                        ],
                    ),
                ):
                    runpy.run_path(
                        str(ROOT / "scripts/prepare_native.py"),
                        run_name="__main__",
                    )
                copied = load_profile(root / "copied/profile.json")
                assert copied["backend"] == "docker"
                assert "template_map" not in copied
                with (
                    redirect_stdout(io.StringIO()),
                    patch.object(
                        sys,
                        "argv",
                        [
                            "check_native",
                            "--profile",
                            str(root / "copied/profile.json"),
                            "--check-env",
                        ],
                    ),
                ):
                    runpy.run_path(
                        str(ROOT / "scripts/check_native.py"),
                        run_name="__main__",
                    )
                connection.assert_not_called()
                with pytest.raises(ValueError):
                    bcp_clm.build_job(
                        profile_path,
                        model="Qwen3.6-27B",
                        job_name="fresh-a",
                        jobs_dir=root / "results",
                        harbor_python=interpreter,
                        actor_base_url="http://127.0.0.1:8700/v1",
                        backend="agentenv",
                    )
                (root / "results/fresh-a").mkdir(parents=True)
                with pytest.raises(ValueError, match="already exists"):
                    bcp_clm.build_job(
                        profile_path,
                        model="Qwen3.6-27B",
                        job_name="fresh-a",
                        jobs_dir=root / "results",
                        harbor_python=interpreter,
                        actor_base_url="http://127.0.0.1:8700/v1",
                    )

    def test_real_task_construction_no_actor_gold_and_host_conversion(
        self, request
    ):
        from harnesses import bcp_clm

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            canonical = root / "tasks830.jsonl"
            canonical.write_text(
                "".join(
                    json.dumps(
                        {
                            "task_id": str(i),
                            "question": f"Research question {i}?",
                            "answer": f"HOST_GOLD_SENTINEL_{i}",
                            "domain": "browsecomp_plus",
                        }
                    )
                    + "\n"
                    for i in range(830)
                )
            )
            rows = [
                json.loads(line) for line in canonical.read_text().splitlines()
            ]
            expected_digest = hashlib.sha256(
                json.dumps(
                    rows,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            expected_patch = patch(
                "harnesses.bcp_clm._expected_core_digest",
                return_value=expected_digest,
            )
            expected_patch.start()
            request.addfinalizer(expected_patch.stop)

            def load_profile(path):
                return json.loads(Path(path).read_text())

            with patch(
                "harnesses.native.assets.validate_profile",
                side_effect=load_profile,
            ):
                profile_path = bcp_clm.stage_tasks(
                    canonical,
                    root / "stage",
                    backend="agentenv",
                    template="verified-generic-bcp",
                    service_url="https://corpus.example",
                    owner="test",
                    harbor_asset=root / "harbor16",
                    harbor_manifest=root / "harbor16.json",
                )
                plan = bcp_clm.build_job(
                    profile_path,
                    model="Qwen3.6-27B",
                    job_name="one",
                    jobs_dir=root / "results",
                    harbor_python=root / "venv/bin/python",
                    actor_base_url="https://model.example/v1",
                )
            from harnesses.native.assets import validate_tasks

            assert len(validate_tasks(root / "stage/tasks", "bcp-clm")) == 830
            for path in (root / "stage/tasks").rglob("*"):
                if path.is_file():
                    assert "HOST_GOLD_SENTINEL" not in path.read_text()
            assert (
                "https://corpus.example"
                in (root / "stage/bcp_skill/_bcp_call.py").read_text()
            )
            kw = plan["job"]["agents"][0]["kwargs"]
            assert plan["job"]["n_attempts"] == 1
            for key, value in {
                "max_steps": 30,
                "temperature": 0,
                "enable_thinking": False,
                "max_tokens": 4096,
                "context_budget_tokens": 28672,
                "max_num_retry_on_limit": 6,
                "allow_edit_growth": "shrink",
            }.items():
                assert kw[key] == value
            trial = root / "trials/full-id__trial"
            (trial / "agent/context_snapshots").mkdir(parents=True)
            (trial / "verifier").mkdir()
            (trial / "result.json").write_text(
                json.dumps({"task_id": {"path": "/tasks/0"}})
            )
            (trial / "agent/trajectory.json").write_text(
                '[{"role":"assistant"}]'
            )
            (trial / "agent/context_snapshots/turn-0001.json").write_text(
                '{"messages": [1]}'
            )
            (trial / "agent/usage.json").write_text(
                '{"n_lm_calls": 4, "n_bash": 2, "prompt_tokens": 50}'
            )
            (trial / "verifier/answer.txt").write_text("actor answer")
            out = bcp_clm.convert_episodes(
                root / "trials",
                canonical,
                root / "episodes.jsonl",
                model="Qwen3.6-27B",
                expected_ids=["0"],
            )
            episode = json.loads(out.read_text())
            assert episode["gold_answer"] == "HOST_GOLD_SENTINEL_0"
            assert episode["pred_answer"] == "actor answer"
            assert episode["turns"] == 4
            assert "score" not in episode
            bad = root / "wrong830.jsonl"
            changed = [dict(row) for row in rows]
            changed[0]["answer"] = "not the canonical answer"
            bad.write_text("".join(json.dumps(row) + "\n" for row in changed))
            with pytest.raises(ValueError):
                bcp_clm.canonical_rows(bad)


class TestUploadNamespaceRegression:

    @run_async
    async def test_large_nested_upload_uses_only_root_exec_namespace(self):

        class StrictEnvironment(MockEnvironment):

            def __init__(self):
                self.calls = []

                async def forbidden(*args, **kwargs):
                    raise AssertionError(
                        "large upload must not use files API namespace"
                    )

                self._sandbox = SimpleNamespace(
                    files=SimpleNamespace(write=forbidden)
                )

            async def exec(self, command, **kwargs):
                if kwargs.get("cwd") != "/" or kwargs.get("user") != "root":
                    raise AssertionError(
                        "envd bootstrap requires explicit root cwd and user"
                    )
                if "base64 -d >" in command and (
                    not command.startswith("mkdir -p ")
                ):
                    raise AssertionError(
                        "each decode must bootstrap its own exec namespace"
                    )
                self.calls.append(command)
                result = await super().exec(command, **kwargs)
                if command.startswith("mkdir -p ") and "&&" not in command:
                    import shlex
                    import shutil

                    shutil.rmtree(shlex.split(command)[2])
                return result

        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "source"
            target = (
                Path(td) / "new parent 'quoted'" / "nested" / "spell-bundle.tar"
            )
            source.write_bytes(bytes(range(256)) * 5000)
            env = StrictEnvironment()
            await env.upload_file(source, target)
            assert source.read_bytes() == target.read_bytes()
            assert env.calls[0].startswith("mkdir -p ")
            assert any("base64 -d >" in command for command in env.calls)
            assert env.calls[-1].startswith("mkdir -p ")

    @run_async
    async def test_parent_creation_failure_aborts_before_writes(self):
        env = MockEnvironment()

        async def fail(command, **kwargs):
            assert kwargs == {"user": "root", "cwd": "/"}
            return SimpleNamespace(return_code=1)

        env.exec = fail
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "source"
            source.write_bytes(b"x" * (1024 * 1024 + 1))
            with pytest.raises(RuntimeError, match="upload parent directory"):
                await env.upload_file(source, Path(td) / "missing" / "target")
