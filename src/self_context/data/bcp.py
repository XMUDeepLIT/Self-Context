"""Local BrowseComp-Plus preparation and structural checks (not grading)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path


def package_root() -> Path:
    """Return the release resource root containing BCP provenance."""
    return Path(__file__).resolve().parents[3]


def provenance() -> dict:
    """Read the recorded BCP source and data inventory."""
    return json.loads(
        (
            package_root() / "benchmarks/configs/provenance/bcp_sources.json"
        ).read_text()
    )


def sha256(path: Path) -> str:
    """Compute a file's SHA-256 digest incrementally."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict]:
    """Read nonempty JSONL records from a local data file."""
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def task_core_digest(rows: list[dict]) -> str:
    """Hash the canonical task fields independently of JSON formatting."""
    keys = ("task_id", "question", "answer", "domain")
    core = [{key: row[key] for key in keys} for row in rows]
    blob = json.dumps(
        core, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def make_tasks(queries: list[dict]) -> list[dict]:
    """Full set, not build_tasks.py's screened and shuffled 200-query subset."""
    ids = [r["query_id"] for r in queries]
    if any(not isinstance(q, str) or not q.isdigit() for q in ids):
        raise ValueError("query_id must be a numeric string")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate query_id")
    rows = []
    for query in sorted(queries, key=lambda r: int(r["query_id"])):
        if not all(isinstance(query[k], str) for k in ("question", "answer")):
            raise ValueError("question and answer must be strings")
        rows.append(
            {
                "task_id": query["query_id"],
                "question": query["question"],
                "answer": query["answer"],
                "domain": "browsecomp_plus",
            }
        )
    return rows


def check_tasks(rows: list[dict], expected: dict) -> None:
    """Validate canonical task identities, counts, and recorded fields."""
    ids = [r["task_id"] for r in rows]
    if len(rows) != expected["tasks"] or len(set(ids)) != len(rows):
        raise ValueError("wrong task count or duplicate task_id")
    if task_core_digest(rows) != expected["tasks_core_sha256"]:
        raise ValueError("tasks differ from the evaluated 830-query core")


def load_vendor(name: str):
    """Import only our bundled module, without sibling projects on sys.path."""
    path = package_root() / "benchmarks/vendor/bcp/src" / (name + ".py")
    spec = importlib.util.spec_from_file_location(
        "_self_context_bcp_" + name, path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_shards(data: Path, name: str) -> None:
    """Fail before writing output if a snapshot is partial or changed."""
    source = next(s for s in provenance()["sources"] if s["local_dir"] == name)
    expected = {
        n: v["etag"]
        for n, v in source["files"].items()
        if n.endswith(".parquet")
    }
    actual = {
        str(p.relative_to(data / name))
        for p in (data / name / "data").glob("*.parquet")
    }
    if actual != set(expected):
        raise ValueError(
            f"{name}: expected exactly the pinned parquet shard names"
        )
    for rel, digest in expected.items():
        if sha256(data / name / rel) != digest:
            raise ValueError(f"{name}/{rel}: SHA256 mismatch")


def check_offsets(build: Path, expected: dict, scan: bool = False) -> dict:
    """Check corpus bounds and optionally every record's offsets."""
    offsets = json.loads((build / "corpus_offsets.json").read_text())
    size = (build / "corpus.jsonl").stat().st_size
    if (
        len(offsets) != expected["documents"]
        or size != expected["corpus_bytes"]
    ):
        raise ValueError("corpus count/size differs from evaluated build")
    position = 0
    with (build / "corpus.jsonl").open("rb") as stream:
        for docid, entry in offsets.items():
            if (
                not isinstance(entry, list)
                or len(entry) != 2
                # Wire integer fields reject bool and numeric subclasses.
                # pylint: disable-next=unidiomatic-typecheck
                or any(type(x) is not int for x in entry)
            ):
                raise ValueError("invalid offset entry")
            start, length = entry
            if start != position or length <= 0 or start + length > size:
                raise ValueError("noncontiguous or out-of-bounds corpus offset")
            if scan:
                stream.seek(start)
                raw = stream.read(length)
                row = json.loads(raw)
                if str(row["docid"]) != docid or not raw.endswith(b"\n"):
                    raise ValueError(
                        "offset does not address the named document"
                    )
                if not all(isinstance(row[k], str) for k in ("text", "url")):
                    raise ValueError("invalid document fields")
            position += length
    if position != size:
        raise ValueError("offset table does not cover corpus")
    return {"documents": len(offsets), "corpus_bytes": size, "scanned": scan}


def check_tokenizer(directory: Path) -> None:
    """Validate local tokenizer files against the recorded artifact digests."""
    for name, digest in provenance()["tokenizer"]["sha256"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"tokenizer identity mismatch: {name}")
