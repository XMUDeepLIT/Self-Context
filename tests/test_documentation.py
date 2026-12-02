"""Check local documentation links and runnable command examples."""

import re
from pathlib import Path


def test_first_party_documentation_links_are_local_and_resolve():
    root = Path(__file__).resolve().parents[1]
    documents = [
        root / "README.md",
        root / "README_zh.md",
        root / "CONTRIBUTING.md",
        root / "CONTRIBUTING_zh.md",
        root / "benchmarks/README.md",
        root / "benchmarks/README_zh.md",
        root / "benchmarks/configs/README.md",
        root / "benchmarks/configs/README_zh.md",
        root / "scripts/README.md",
        root / "scripts/README_zh.md",
        root / "src/self_context/protocols/API.md",
        root / "src/self_context/protocols/API_zh.md",
        *sorted((root / "docs").glob("*.md")),
        root / "docs/paper/README.md",
        *sorted((root / "docs/zh").glob("*.md")),
        root / "docs/zh/paper/README.md",
    ]
    for document in documents:
        assert document.is_file(), document
        for target in re.findall(
            r"\[[^\]]*\]\(([^\s)]+)\)", document.read_text(encoding="utf-8")
        ):
            if target.startswith(("http:", "https:", "mailto:", "#")):
                continue
            path = (document.parent / target.split("#", 1)[0]).resolve()
            assert path.is_relative_to(root), (document.as_posix(), target)
            assert path.exists(), (document.as_posix(), target)


def test_root_readme_explains_actual_experiment_scope():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    for term in (
        "Qwen3.6-27B",
        "Qwen3.8-27B",
        "830",
        "89",
        "100",
        "SLA",
        "CLM",
        "Spell",
        "ACM",
        "Context-Folding",
        "Self-Compact",
        "Mem1",
        "AgentENV",
    ):
        assert term in readme
    for forbidden in ("/fs/", "/nvme/", "tree" + "flow"):
        assert forbidden not in readme.casefold()


def test_bilingual_documentation_parity():
    root = Path(__file__).resolve().parents[1]
    en_docs = {path.name for path in (root / "docs").glob("*.md")}
    zh_docs = {path.name for path in (root / "docs/zh").glob("*.md")}
    assert en_docs == zh_docs
    assert (root / "docs/zh/paper/README.md").is_file()

    readme_zh = (root / "README_zh.md").read_text(encoding="utf-8")
    for term in (
        "Qwen3.6-27B",
        "Qwen3.8-27B",
        "830",
        "89",
        "100",
        "Vanilla Harness",
        "ACM",
        "Context-Folding",
    ):
        assert term in readme_zh

    zh_documents = [
        root / "README_zh.md",
        root / "CONTRIBUTING_zh.md",
        root / "benchmarks/README_zh.md",
        root / "benchmarks/configs/README_zh.md",
        root / "scripts/README_zh.md",
        root / "src/self_context/protocols/API_zh.md",
        *sorted((root / "docs/zh").glob("*.md")),
        root / "docs/zh/paper/README.md",
    ]
    for document in zh_documents:
        text = document.read_text(encoding="utf-8").casefold()
        for forbidden in ("/fs/", "/nvme/", "tree" + "flow"):
            assert forbidden not in text, (document.as_posix(), forbidden)


def test_documented_commands_preserve_packaged_paths_and_child_environment():
    root = Path(__file__).resolve().parents[1]
    for name in (
        "README.md",
        "README_zh.md",
        "docs/running.md",
        "docs/zh/running.md",
    ):
        text = (root / name).read_text(encoding="utf-8")
        assert not re.search(r"^export SELF_CONTEXT_ROOT=", text, re.MULTILINE)
        assert "unset" in text
    bcp = (root / "docs/browsecomp-plus.md").read_text(encoding="utf-8")
    for command in (
        'export MODEL_DIR="$MODEL_STORAGE/Qwen"',
        '--tokenizer retrieval --output-dir "$MODEL_STORAGE"',
        '--data-dir "$DATA_DIR/bcp"',
        '--build "$DATA_DIR/bcp/build"',
    ):
        assert command in bcp
    clm = (root / "docs/bcp-clm.md").read_text(encoding="utf-8")
    assert (
        'subprocess.run(plan["argv"], env={**os.environ, **plan["environment"]}'
        in clm
    )
    gateway = (root / "docs/gateway.md").read_text(encoding="utf-8")
    assert 'OpenAI(base_url="http://127.0.0.1:8700/v1"' in gateway
    assert 'Anthropic(base_url="http://127.0.0.1:8700"' in gateway
