"""Check local documentation links and runnable command examples."""

import re
from pathlib import Path


def test_first_party_documentation_links_are_local_and_resolve():
    root = Path(__file__).resolve().parents[1]
    documents = [
        root / "README.md",
        root / "CONTRIBUTING.md",
        *sorted((root / "docs").glob("*.md")),
    ]
    for document in documents:
        for target in re.findall(
            r"\[[^\]]*\]\(([^\s)]+)\)", document.read_text()
        ):
            if target.startswith(("http:", "https:", "mailto:", "#")):
                continue
            path = (document.parent / target.split("#", 1)[0]).resolve()
            assert path.is_relative_to(root), (document.name, target)
            assert path.exists(), (document.name, target)


def test_root_readme_explains_actual_experiment_scope():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text()
    for term in (
        "Qwen3.6-27B",
        "Qwen3.8-27B",
        "830",
        "89",
        "100",
        "SLA",
        "CLM",
        "SPELL",
        "ACM-Style",
        "Context-Folding",
        "Self-Compacting",
        "MEM1",
        "AgentENV",
    ):
        assert term in readme
    for forbidden in ("/fs/", "/nvme/", "tree" + "flow"):
        assert forbidden not in readme.casefold()


def test_documented_commands_preserve_packaged_paths_and_child_environment():
    root = Path(__file__).resolve().parents[1]
    for name in ("README.md", "docs/running.md"):
        text = (root / name).read_text()
        assert not re.search(r"^export SELF_CONTEXT_ROOT=", text, re.MULTILINE)
        assert "unset" in text
    bcp = (root / "docs/browsecomp-plus.md").read_text()
    for command in (
        'export MODEL_DIR="$MODEL_STORAGE/Qwen"',
        '--tokenizer retrieval --output-dir "$MODEL_STORAGE"',
        '--data-dir "$DATA_DIR/bcp"',
        '--build "$DATA_DIR/bcp/build"',
    ):
        assert command in bcp
    clm = (root / "docs/bcp-clm.md").read_text()
    assert (
        'subprocess.run(plan["argv"], env={**os.environ, **plan["environment"]}'
        in clm
    )
    gateway = (root / "docs/gateway.md").read_text()
    assert 'OpenAI(base_url="http://127.0.0.1:8700/v1"' in gateway
    assert 'Anthropic(base_url="http://127.0.0.1:8700"' in gateway
