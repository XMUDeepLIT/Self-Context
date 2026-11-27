"""The TB actor exception is packaged, task-bound and byte-exact."""

import hashlib

import pytest

from harnesses.native import tb_actor_fixtures
from harnesses.native.assets import validate_tasks
from harnesses.native.tb_actor_attestations import ATTESTATIONS


def fingerprint(path):
    raw = path.read_bytes()
    return {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


@pytest.fixture(name="registered")
def registered_fixture(tmp_path, monkeypatch):
    task = tmp_path / "official-task"
    fixture = task / "environment/project/tests"
    fixture.mkdir(parents=True)
    (fixture / "nested").mkdir()
    (fixture / "nested/test_project.py").write_bytes(b"assert True\n")
    (task / "environment/Dockerfile").write_bytes(b"FROM example\n")
    (task / "instruction.md").write_bytes(b"Repair the project\n")
    (task / "task.toml").write_text(
        'schema_version="1.1"\n[agent]\n[verifier]\n[environment]\n'
    )
    (task / "tests").mkdir()
    (task / "tests/test.sh").write_bytes(b"true\n")
    entry = {
        "bindings": {
            name: fingerprint(task / name)
            for name in (
                "instruction.md",
                "task.toml",
                "environment/Dockerfile",
            )
        },
        "fixtures": {
            "environment/project/tests": {
                "files": {
                    "nested/test_project.py": fingerprint(
                        fixture / "nested/test_project.py"
                    )
                }
            }
        },
    }
    monkeypatch.setattr(tb_actor_fixtures, "ATTESTATIONS", {task.name: entry})
    return task, fixture, entry


def validate(task, benchmark="terminal-bench"):
    return validate_tasks(task.parent, benchmark, expected_count=1)


def test_exact_registered_fixture(registered):
    task, _, _ = registered
    assert validate(task) == [task.name]


@pytest.mark.parametrize(
    "relative",
    [
        "environment/project/tests/nested/test_project.py",
        "instruction.md",
        "task.toml",
        "environment/Dockerfile",
    ],
)
def test_mutation_rejected(registered, relative):
    task, _, _ = registered
    with (task / relative).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate(task)


def test_same_size_mutation_rejected(registered):
    task, fixture, _ = registered
    (fixture / "nested/test_project.py").write_bytes(b"assert None\n")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate(task)


@pytest.mark.parametrize("name", ["extra.py", "test.sh", "empty-directory"])
def test_extra_entries_rejected(registered, name):
    task, fixture, _ = registered
    path = fixture / name
    if name == "empty-directory":
        path.mkdir()
    else:
        path.write_bytes(b"unregistered")
    with pytest.raises(ValueError, match="tree mismatch"):
        validate(task)


def test_deleted_fixture_rejected(registered):
    task, fixture, _ = registered
    (fixture / "nested/test_project.py").unlink()
    (fixture / "nested").rmdir()
    fixture.rmdir()
    with pytest.raises(ValueError, match="Missing TB project fixture"):
        validate(task)


@pytest.mark.parametrize("target", ["file", "directory", "ancestor", "binding"])
def test_symlinks_rejected(registered, target):
    task, fixture, _ = registered
    if target == "file":
        path = fixture / "nested/test_project.py"
    elif target == "directory":
        path = fixture / "nested"
    elif target == "ancestor":
        path = fixture.parent
    else:
        path = task / "instruction.md"
    saved = path.with_name(path.name + "-saved")
    path.rename(saved)
    try:
        path.symlink_to(saved, target_is_directory=saved.is_dir())
    except OSError as exc:
        pytest.skip(f"Host does not support symlinks: {exc}")
    with pytest.raises(ValueError, match="Symlink"):
        validate(task)


def test_unrelated_task_rejected(registered):
    task, _, _ = registered
    renamed = task.with_name("unrelated-task")
    task.rename(renamed)
    with pytest.raises(ValueError, match="Verifier material"):
        validate(renamed)


@pytest.mark.parametrize(
    "name", ["tests", "test.sh", "solution.sh", "task.json"]
)
def test_unregistered_verifier_material_rejected(registered, name):
    task, _, _ = registered
    path = task / "environment" / name
    if name == "tests":
        path.mkdir()
    else:
        path.write_bytes(b"unregistered")
    with pytest.raises(ValueError, match="Verifier material"):
        validate(task)


@pytest.mark.parametrize(
    "unsafe", ["../tests", "/tests", "C:/tests", "a\\tests", "a/../tests"]
)
def test_unsafe_attestation_path_rejected(registered, unsafe):
    task, _, entry = registered
    fixture = entry["fixtures"].pop("environment/project/tests")
    entry["fixtures"][unsafe] = fixture
    with pytest.raises(ValueError):
        validate(task)


def test_qc_guard_not_relaxed(registered):
    task, _, _ = registered
    with pytest.raises(ValueError, match="Verifier material"):
        validate(task, benchmark="qwenclawbench")


def test_no_registration_means_no_exception(registered, monkeypatch):
    task, _, _ = registered
    monkeypatch.setattr(tb_actor_fixtures, "ATTESTATIONS", {})
    with pytest.raises(ValueError, match="Verifier material"):
        validate(task)


@pytest.mark.parametrize(
    "relative",
    [
        ".",
        "environment",
        "environment/project",
        "environment/project/tests",
        "environment/project/tests/nested/test_project.py",
        "environment/Dockerfile",
    ],
)
def test_symlink_guard_without_host_privileges(
    registered, monkeypatch, relative
):
    task, _, _ = registered
    path_type = type(task)
    original = path_type.is_symlink
    forbidden = task / relative
    monkeypatch.setattr(
        path_type,
        "is_symlink",
        lambda path: path == forbidden or original(path),
    )
    with pytest.raises(ValueError, match="Symlink|ordinary directory"):
        validate(task)


def test_packaged_inventory_is_narrow():
    assert set(ATTESTATIONS) == {
        "break-filter-js-from-html",
        "circuit-fibsqrt",
        "large-scale-text-editing",
        "overfull-hbox",
        "schemelike-metacircular-eval",
    }
    assert (
        sum(
            len(fixture["files"])
            for task in ATTESTATIONS.values()
            for fixture in task["fixtures"].values()
        )
        == 76
    )
    for task in ATTESTATIONS.values():
        assert set(task["fixtures"]) == {"environment/tests"}
        assert "environment/Dockerfile" in task["bindings"]
