"""The run-owned SPELL launcher remains executable after archive extraction."""

import shutil
import subprocess
from pathlib import Path

from self_context.config import Site
from self_context.execution.staging import stage_spell


def test_staged_launcher_is_executable_without_changing_source(
    tmp_path, monkeypatch
):
    source = tmp_path / "source"
    scripts = source / "benchmarks/baselines/spell/bcp"
    scripts.mkdir(parents=True)
    launcher = scripts / "spell-bench-local"
    content = "#!/bin/sh\nprintf ready\n"
    launcher.write_text(content)
    launcher.chmod(0o600)
    pinned = Path(__file__).resolve().parents[1] / "benchmarks/baselines/spell"
    shutil.copyfile(
        pinned / "bcp/bcp-tc.agent.edn", scripts / "bcp-tc.agent.edn"
    )
    config = source / "benchmarks/baselines/spell/upstream/config"
    shutil.copytree(pinned / "upstream/config", config)
    bundle = tmp_path / "bundle.tar"
    bundle.touch()
    monkeypatch.setenv("SPELL_BUNDLE", str(bundle))
    output = tmp_path / "run"
    output.mkdir()
    site = Site(
        source,
        "http://localhost/v1",
        tmp_path / "models",
        tmp_path / "data",
        output,
    )
    stage_spell(site, output)
    staged = output / "spell-runtime/bcp/spell-bench-local"
    assert staged.read_text() == content
    assert launcher.stat().st_mode & 0o777 == 0o600
    assert staged.stat().st_mode & 0o777 == 0o700
    result = subprocess.run(
        [str(staged)], capture_output=True, text=True, check=True
    )
    assert result.stdout == "ready"
    assert (
        output / "spell-runtime/bundle/spell-bundle.tar"
    ).resolve() == bundle
    runtime = output / "spell-runtime"
    staged_config = runtime / "upstream/config"
    expected = {
        path.relative_to(config): path.read_bytes()
        for path in config.rglob("*")
        if path.is_file()
    }
    actual = {
        path.relative_to(staged_config): path.read_bytes()
        for path in staged_config.rglob("*")
        if path.is_file()
    }
    assert actual == expected
    assert not any(path.is_symlink() for path in staged_config.rglob("*"))
    profile = runtime / "bcp/bcp-tc.agent.edn"
    assert (
        profile.read_bytes() == (pinned / "bcp/bcp-tc.agent.edn").read_bytes()
    )
    for relative in (
        "../upstream/config/agent-profiles/base-tc.agent.edn",
        "../upstream/config/prompts/sysprompt-toolcall.txt",
    ):
        assert relative in profile.read_text()
        assert (profile.parent / relative).read_bytes() == (
            pinned / "bcp" / relative
        ).read_bytes()
    # The run owns these inputs: removing fixture sources must not break references.
    shutil.rmtree(source)
    assert all(
        (profile.parent / relative).is_file()
        for relative in (
            "../upstream/config/agent-profiles/base-tc.agent.edn",
            "../upstream/config/prompts/sysprompt-toolcall.txt",
        )
    )
