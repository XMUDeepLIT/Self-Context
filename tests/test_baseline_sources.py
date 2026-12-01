"""Baseline source integrity, resource staging, and context-policy behavior."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import importlib.util
import json
import os
import re
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "baseline_vendor", ROOT / "scripts/vendor_baselines.py"
)
VENDOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VENDOR)
MANIFEST = json.loads(
    (ROOT / "benchmarks/configs/provenance/baseline_sources.json").read_text()
)


def _vendor_fixture(tmp_path, monkeypatch):
    baseline = tmp_path / "benchmarks/baselines/example"
    baseline.mkdir(parents=True)
    data = b"pass\n"
    (baseline / "adapter.py").write_bytes(data)
    support = b"Example adapter\n"
    (baseline / "README.md").write_bytes(support)
    manifest = {
        "files": [
            {
                "path": "benchmarks/baselines/example/adapter.py",
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
        ],
        "support_files": ["benchmarks/baselines/example/README.md"],
        "support_hashes": {
            "benchmarks/baselines/example/README.md": hashlib.sha256(
                support
            ).hexdigest()
        },
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(VENDOR, "ROOT", tmp_path)
    monkeypatch.setattr(VENDOR, "BASELINES", tmp_path / "benchmarks/baselines")
    monkeypatch.setattr(VENDOR, "MANIFEST", path)
    return manifest, path


def test_vendor_rejects_incorrect_recorded_byte_count(tmp_path, monkeypatch):
    manifest, path = _vendor_fixture(tmp_path, monkeypatch)
    manifest["files"][0]["bytes"] += 1
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Byte-count mismatch"):
        VENDOR.verify()


def test_vendor_rejects_duplicate_inventory_entries(tmp_path, monkeypatch):
    manifest, path = _vendor_fixture(tmp_path, monkeypatch)
    manifest["files"].append(manifest["files"][0])
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate baseline inventory"):
        VENDOR.verify()


def test_vendor_rejects_orphan_support_hash(tmp_path, monkeypatch):
    manifest, path = _vendor_fixture(tmp_path, monkeypatch)
    manifest["support_hashes"]["benchmarks/baselines/example/removed.py"] = (
        "0" * 64
    )
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Support-file hash inventory"):
        VENDOR.verify()


def test_vendor_rejects_unlisted_baseline_file(tmp_path, monkeypatch):
    _vendor_fixture(tmp_path, monkeypatch)
    (tmp_path / "benchmarks/baselines/example/unlisted.py").write_bytes(
        b"pass\n"
    )
    with pytest.raises(ValueError, match="Unexpected/missing baseline files"):
        VENDOR.verify()


class TestBaselineSources:

    def test_offline_manifest_verification(self):
        VENDOR.verify()

    def _load_support(self, relative):
        path = ROOT / relative
        return runpy.run_path(str(path), run_name="baseline_unit_support")

    def test_acm_independent_payload_staging(self):
        support = self._load_support("benchmarks/baselines/acm/resources.py")
        with tempfile.TemporaryDirectory() as directory:
            staged = support["stage_payload"](Path(directory) / "payload")
            assert {p.name for p in staged.iterdir()} == set(
                support["PAYLOAD_FILES"]
            )
            for name in support["PAYLOAD_FILES"]:
                assert (staged / name).read_bytes() == (
                    ROOT / "benchmarks/baselines/acm/payload" / name
                ).read_bytes()
            (staged / "harbor_hooked_agent.py").unlink()
            with pytest.raises(FileNotFoundError):
                support["validate_payload"](staged)
        assert (ROOT / "benchmarks/baselines/acm/policy.yaml").is_file()

    def test_clm_endpoint_binding_preserves_operation_body(self):
        support = self._load_support("benchmarks/baselines/clm/skills.py")
        with tempfile.TemporaryDirectory() as directory:
            endpoint = 'https://retrieval.example:8490/a"b'
            staged = support["stage_skill"](Path(directory) / "skill", endpoint)
            namespace = runpy.run_path(str(staged / "_bcp_call.py"))
            with (
                patch.object(
                    sys, "argv", ["search", '{"query": "native tools"}']
                ),
                patch("urllib.request.urlopen") as urlopen,
            ):
                urlopen.return_value.read.return_value = b'{"results": []}'
                namespace["call"]("search")
            request = urlopen.call_args.args[0]
            assert request.full_url == endpoint + "/search"
            assert json.loads(request.data) == {"query": "native tools"}
            assert request.get_header("Content-type") == "application/json"
            assert urlopen.call_args.kwargs["timeout"] == 300
            for name in ("search", "get_document", "finish", "SKILL.md"):
                assert (staged / name).read_bytes() == (
                    ROOT / "benchmarks/baselines/clm/bcp_skill" / name
                ).read_bytes()
            with pytest.raises(FileExistsError):
                support["stage_skill"](staged, endpoint)
        for endpoint in (
            "http://user:password@host",
            "http://host/?key=x",
            "file:///tmp/a",
            "http://host/#x",
        ):
            with pytest.raises(ValueError):
                support["validate_search_url"](endpoint)

    def test_spell_resource_preflight_without_importing_harbor(self):
        support = self._load_support("benchmarks/baselines/spell/resources.py")
        with pytest.raises(ValueError, match="shim"):
            support["validate_resources"]({}, "/nonexistent/bundle.tar")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle.tar"
            bundle.touch()
            shim = root / "shim"
            shim.mkdir()
            (shim / "musl_shim.sh").touch()
            env = {
                "SELF_CONTEXT_SHIM": str(shim),
                "SELF_CONTEXT_API_BASE": "http://model.example/v1",
                "OPENAI_API_KEY": "unit-placeholder",
            }
            assert all(
                row["available"]
                for row in support["validate_resources"](env, bundle).values()
            )

    def test_all_eight_source_definitions(self):
        assert set(MANIFEST["baselines"]) == {
            "vanilla",
            "sla",
            "clm",
            "spell",
            "acm",
            "folding",
            "selfcompact",
            "mem1",
        }
        assert (
            MANIFEST["baselines"]["mem1"]["revision"]
            == "7571dccad9cbabc95ac7f46de4998e48a5472a19"
        )
        assert "CC-BY-NC-4.0" in MANIFEST["baselines"]["clm"]["license"]

    def test_source_allowlist_and_small_files(self):
        for row in MANIFEST["files"]:
            path = Path(row["path"])
            assert path.is_relative_to("benchmarks/baselines")
            assert ".." not in path.parts
            assert not set(path.parts) & {
                "logs",
                "jobs",
                ".git",
                "__pycache__",
                "pod_configs",
            }
            assert path.suffix not in {
                ".log",
                ".pyc",
                ".jar",
                ".tar",
                ".whl",
                ".jsonl",
            }
            if path.suffix == ".yaml":
                assert path.as_posix() == "benchmarks/baselines/acm/policy.yaml"
            assert row["bytes"] < 200000
            assert not (ROOT / path).is_symlink()
            VENDOR.scan((ROOT / path).read_bytes(), str(path))
        data = [r["path"] for r in MANIFEST["files"] if "/data/" in r["path"]]
        assert data == ["benchmarks/baselines/spell/upstream/data/pricing.edn"]

    def test_credentials_are_rejected_without_echoing_them(self):
        fake = "sk-" + "x" * 32
        with pytest.raises(ValueError) as error:
            VENDOR.scan(fake.encode(), "test-file")
        assert fake not in str(error.value)
        for row in MANIFEST["files"]:
            if not row["path"].endswith(".py"):
                continue
            tree = ast.parse((ROOT / row["path"]).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Dict):
                    for key, value in zip(node.keys, node.values):
                        if (
                            isinstance(key, ast.Constant)
                            and key.value
                            in (
                                "api_key",
                                "OPENAI_API_KEY",
                                "SPELL_CHAT_API_KEY",
                            )
                        ) and (
                            isinstance(value, ast.Constant)
                            and isinstance(value.value, str)
                        ):
                            assert value.value in (
                                "",
                                "EMPTY",
                                "sk-no-key-required",
                            )

    def test_memory_policy_settings_and_call_window_limits(self):
        for baseline in ("selfcompact", "mem1"):
            spec = importlib.util.spec_from_file_location(
                "memory_policy_test",
                ROOT / "benchmarks/baselines" / baseline / "controllers.py",
            )
            policy = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(policy)
            with (
                tempfile.TemporaryDirectory() as directory,
                patch(
                    "baselines.context_policies.controllers.tokenizer",
                    return_value=object(),
                ),
            ):
                context = policy.Context(
                    baseline,
                    "model",
                    [{"role": "user", "content": "task"}],
                    [],
                    directory,
                    "session",
                    client=object(),
                )
                assert context.selfcheck_min_tokens == 40000
                assert context.selfcheck_min_round == 3
                assert context.selfcheck_period == 2
                assert context.max_output == 32768
                context.calls = 100
                with pytest.raises(
                    policy.MethodBudget, match="100 total model calls"
                ):
                    asyncio.run(context.call_server([]))
                context.calls = 0
                with (
                    patch.object(context, "count_tokens", return_value=131057),
                    pytest.raises(policy.MethodBudget, match="context window"),
                ):
                    asyncio.run(context.call_server([]))
                assert context.calls == 0

    def test_native_memory_bridge_requires_real_complete_tool_results(self):
        for baseline in ("selfcompact", "mem1"):
            spec = importlib.util.spec_from_file_location(
                "memory_policy_test",
                ROOT / "benchmarks/baselines" / baseline / "controllers.py",
            )
            policy = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(policy)
            with patch.dict(sys.modules, controllers=policy):
                bridge = self._load_support(
                    f"benchmarks/baselines/{baseline}/native_bridge.py"
                )
            session = bridge["NativeSession"].__new__(bridge["NativeSession"])
            session.bench = "qwenclaw"
            tool_call = {
                "id": "call_one",
                "function": {"name": "read", "arguments": '{"path":"x"}'},
            }
            session.last = {"role": "assistant", "tool_calls": [tool_call]}
            received = dict(tool_call, id="callone")
            assistant = {"role": "assistant", "tool_calls": [received]}
            tool = {
                "role": "tool",
                "tool_call_id": "callone",
                "content": "actual result",
            }
            body = {"messages": [assistant, tool]}
            assert session.delta(body) == [dict(tool, tool_call_id="call_one")]
            assert body["messages"][1]["tool_call_id"] == "callone"
            with pytest.raises(policy.ProtocolFailure, match="Missing genuine"):
                session.delta({"messages": [assistant]})
            with pytest.raises(policy.ProtocolFailure, match="duplicate"):
                session.delta({"messages": [assistant, tool, tool]})

    def test_cli_policy_patch_payloads(self):
        for model in ("q36", "q38"):
            namespace = {}
            path = (
                ROOT
                / f"benchmarks/baselines/selfcompact/adapters/openclaw_compaction_{model}.py"
            )
            namespace = runpy.run_path(str(path))
            assert (
                namespace["SHA"]
                == "dcf5a830d0002b9eeb7a8b273539bf405735fab556c99a01b6b4baa0c9630c7e"
            )
            assert namespace["PINNED"] == "/app/dist/cli-compaction-DNsNw_k8.js"
            assert namespace["NEW"].startswith(namespace["OLD"])
            assert (
                "qwen3.6-27b" if model == "q36" else "qwen3.8-27b"
            ) in namespace["NEW"]
            assert "return params.sessionEntry;" in namespace["NEW"]

    def test_checked_cli_patch_helper(self):
        namespace = {}
        path = (
            ROOT
            / "benchmarks/baselines/selfcompact/adapters/apply_cli_patch.py"
        )
        namespace = runpy.run_path(str(path))
        apply = namespace["patch_text"]
        source = "before OLD after"
        expected = hashlib.sha256(source.encode()).hexdigest()
        assert apply(source, "OLD", "NEW", expected) == "before NEW after"
        with pytest.raises(ValueError, match="hash"):
            apply(source, "OLD", "NEW", "0" * 64)
        with pytest.raises(ValueError, match="exactly once"):
            apply("OLD OLD", "OLD", "NEW")

    def test_mem1_sources_and_local_fetch(self):
        path = ROOT / "benchmarks/baselines/mem1/source_manifest.json"
        source = json.loads(path.read_text())
        assert len(source["files"]) == 4
        assert all(r["exit_code"] == 0 for r in source["files"])
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "mem1"
            with patch.object(
                VENDOR.subprocess,
                "run",
                side_effect=AssertionError(
                    "MEM1 fetch should copy bundled files"
                ),
            ):
                VENDOR.fetch("mem1", destination)
            for row in source["files"]:
                assert (
                    hashlib.sha256(
                        (destination / row["path"]).read_bytes()
                    ).hexdigest()
                    == row["sha256"]
                )
            assert len((destination / "LICENSE").read_bytes()) == 1092

    @pytest.mark.parametrize("mismatch", (None, "upstream", "patched"))
    def test_clm_fetch_checks_pinned_sources_and_applies_patch(self, mismatch):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = root / "clm"
            relative = "clm/clm_harness/clm_agent/harness.py"
            upstream = b"upstream actor\n"
            patched = b"patched actor\n"
            config = {
                "baselines": {"clm": MANIFEST["baselines"]["clm"]},
                "clm_external_files": {
                    relative: "0" * 64
                    if mismatch == "upstream"
                    else VENDOR.digest(upstream)
                },
                "clm_patched_files": [
                    {
                        "path": relative,
                        "sha256": "0" * 64
                        if mismatch == "patched"
                        else VENDOR.digest(patched),
                    }
                ],
            }
            manifest = root / "sources.json"
            manifest.write_text(json.dumps(config))
            commands = []

            def git(command, *, check):
                assert check
                commands.append(command)
                if command[1] == "clone":
                    source = destination / relative
                    source.parent.mkdir(parents=True)
                    source.write_bytes(upstream)
                elif command[3] == "apply" and "--check" not in command:
                    (destination / relative).write_bytes(patched)

            with (
                patch.object(VENDOR, "MANIFEST", manifest),
                patch.object(VENDOR.subprocess, "run", side_effect=git),
            ):
                if mismatch:
                    expected = (
                        "upstream source mismatch"
                        if mismatch == "upstream"
                        else "Patched CLM mismatch"
                    )
                    with pytest.raises(ValueError, match=expected):
                        VENDOR.fetch("clm", destination)
                else:
                    VENDOR.fetch("clm", destination)
            source = MANIFEST["baselines"]["clm"]
            assert commands[:2] == [
                [
                    "git",
                    "clone",
                    "--no-checkout",
                    source["repository"],
                    str(destination),
                ],
                [
                    "git",
                    "-C",
                    str(destination),
                    "checkout",
                    "--detach",
                    source["revision"],
                ],
            ]
            if mismatch == "upstream":
                assert len(commands) == 2
            else:
                patch_path = str(
                    ROOT / "benchmarks/baselines/clm/patches/local.patch"
                )
                assert commands[2:] == [
                    [
                        "git",
                        "-C",
                        str(destination),
                        "apply",
                        "--check",
                        patch_path,
                    ],
                    ["git", "-C", str(destination), "apply", patch_path],
                ]
                assert (destination / relative).read_bytes() == patched

    def test_folding_fetch_checks_out_pinned_revision(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "FoldAgent"
            with patch.object(VENDOR.subprocess, "run") as run:
                VENDOR.fetch("folding", destination)
            source = MANIFEST["baselines"]["folding"]
            assert [call.args[0] for call in run.call_args_list] == [
                [
                    "git",
                    "clone",
                    "--no-checkout",
                    source["repository"],
                    str(destination),
                ],
                [
                    "git",
                    "-C",
                    str(destination),
                    "checkout",
                    "--detach",
                    source["revision"],
                ],
            ]
            assert all(
                call.kwargs == {"check": True} for call in run.call_args_list
            )

    def test_fetch_refuses_existing_and_bundled_destinations(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(VENDOR.subprocess, "run") as run,
        ):
            for name in ("clm", "mem1", "folding"):
                with pytest.raises(ValueError, match="must not exist"):
                    VENDOR.fetch(name, Path(temporary))
                with pytest.raises(
                    ValueError, match="separate external-source directory"
                ):
                    VENDOR.fetch(
                        name,
                        ROOT / "benchmarks/baselines" / Path(temporary).name,
                    )
            run.assert_not_called()

    def test_memory_runtime_files_and_source_hashes(self):
        reference = MANIFEST["mem1_sources"]
        for baseline in ("selfcompact", "mem1"):
            base = ROOT / "benchmarks/baselines" / baseline
            for relative in MANIFEST["runtime_files"][baseline]:
                assert (base / relative).is_file(), relative
            for row in reference["files"]:
                assert (
                    hashlib.sha256(
                        (
                            base / "official/mem1_public" / row["path"]
                        ).read_bytes()
                    ).hexdigest()
                    == row["sha256"]
                )
            license_data = (base / "official/mem1_public/LICENSE").read_bytes()
            assert (
                hashlib.sha256(license_data).hexdigest()
                == reference["license"]["sha256"]
            )
            assert b"2025 MIT Multisensory Intelligence Group" in license_data

    def test_real_memory_runner_import_and_help(self):
        for baseline in ("selfcompact", "mem1"):
            folder = ROOT / "benchmarks/baselines" / baseline
            env = dict(
                os.environ,
                PYTHONDONTWRITEBYTECODE="1",
                BCP_ROOT=str(ROOT / "benchmarks/vendor/bcp"),
            )
            env["PYTHONPATH"] = os.pathsep.join(
                map(
                    str,
                    (ROOT / "src", ROOT / "benchmarks/vendor/bcp/src", folder),
                )
            )
            help_result = subprocess.run(
                [sys.executable, "-B", str(folder / "run_bcp.py"), "--help"],
                env=env,
                cwd=ROOT,
                text=True,
                capture_output=True,
                timeout=40,
                check=False,
            )
            assert help_result.returncode == 0, help_result.stderr
            assert "--min-tokens" in help_result.stdout

    def test_no_original_workspace_import_path(self):
        for row in MANIFEST["files"]:
            if not row["path"].endswith(".py"):
                continue
            text = (ROOT / row["path"]).read_text()
            for node in ast.walk(ast.parse(text)):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and ast.unparse(node.func).startswith("sys.path.")
                ):
                    assert "/fs/" not in ast.unparse(node)
            assert not re.search(
                "D\\.parents\\[2\\].*context-folding/FoldAgent", text
            )
