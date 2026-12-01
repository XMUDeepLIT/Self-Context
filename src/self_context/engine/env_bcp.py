"""BrowseComp-Plus retrieval environment and task-loading utilities."""

from __future__ import annotations

import glob
import json
import logging
import os
import pickle
import re
import sys
import threading
import time

import httpx

from self_context.resources import benchmarks_root

_LOGGER = logging.getLogger(__name__)

BCP_ROOT = os.environ.get("BCP_ROOT", "")
BCP_SRC = os.path.join(BCP_ROOT, "src") if BCP_ROOT else ""
BCP_BUILD = os.environ.get("BCP_BUILD") or (
    os.path.join(BCP_ROOT, "data", "build") if BCP_ROOT else ""
)

SNIPPET_TOKENS = 512
TOPK_DEFAULT = 10
DOC_WINDOW = 150
PAGE_TOKENS = 4000
MAX_TOOL_CALLS = 30

_bm25 = _store = _tok = None


RETRIEVER = os.environ.get("BCP_RETRIEVER", "bm25")
DENSE_SHARDS = os.environ.get("BCP_DENSE_SHARDS") or os.environ.get(
    "DENSE_INDEX_ROOT", ""
)
DENSE_EMBED_URL = os.environ.get(
    "BCP_EMBED_URL", "http://127.0.0.1:30045/v1/embeddings"
)
DENSE_EMBED_MODEL = os.environ.get("BCP_EMBED_MODEL", "qwen3-embedding-8b")
DENSE_QUERY_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages that "
    "answer the query\nQuery: "
)
_dense = None
# The index is ~1.4 GB and takes ~2 min to load off the network filesystem, so
# it is
# loaded once per process and shared by every worker thread. `DocStore.get` is a
# seek+read on one shared file handle and the HF tokenizer is not reentrant, so
# both
# are serialized; BM25.search is read-only numpy and needs no lock.
_init_lock = threading.Lock()
_store_lock = threading.Lock()
_tok_lock = threading.Lock()


def _build_dir() -> str:
    build = os.environ.get("BCP_BUILD") or BCP_BUILD
    root = os.environ.get("BCP_ROOT") or BCP_ROOT
    if not build and root:
        build = os.path.join(root, "data", "build")
    if not build:
        raise ValueError(
            "Set BCP_ROOT to a runtime directory containing "
            "data/build, or set BCP_BUILD to the prepared "
            "BrowseComp-Plus build directory."
        )
    return build


def _retrieval_source() -> str:
    root = os.environ.get("BCP_ROOT") or BCP_ROOT
    source = os.path.join(root, "src") if root else BCP_SRC
    if source and os.path.isdir(source):
        return source

    source = benchmarks_root() / "vendor" / "bcp" / "src"
    if not (source / "bm25.py").is_file():
        raise FileNotFoundError(
            f"BCP retrieval modules are missing from {source}"
        )
    return str(source)


def _lazy():
    global _bm25, _store, _tok
    if _bm25 is None:
        with _init_lock:
            if _bm25 is None:
                build = _build_dir()
                if not os.environ.get("TEP_TOKENIZER"):
                    raise ValueError(
                        "Set TEP_TOKENIZER to the local Qwen3-8B "
                        "retrieval tokenizer directory."
                    )
                source = _retrieval_source()
                if source not in sys.path:
                    sys.path.insert(0, source)
                # Prepared retrieval modules are selected from the configured
                # source.
                # pylint: disable-next=import-outside-toplevel
                from bm25 import BM25, DocStore

                # Prepared retrieval modules are selected from the configured
                # source.
                # pylint: disable-next=import-outside-toplevel
                from common import decode, encode

                bm25 = BM25.load(os.path.join(build, "bm25.pkl"))
                store = DocStore(build=build)
                _tok = (encode, decode)
                _store = store
                _bm25 = bm25
    return _bm25, _store, _tok


def _dense_index():
    global _dense
    if _dense is None:
        with _init_lock:
            if _dense is None:
                shards = (
                    os.environ.get("BCP_DENSE_SHARDS")
                    or os.environ.get("DENSE_INDEX_ROOT")
                    or DENSE_SHARDS
                )
                if not shards:
                    raise ValueError(
                        "Set BCP_DENSE_SHARDS or DENSE_INDEX_ROOT to "
                        "the dense-index shard directory."
                    )

                # Optional data dependencies load only when this feature is
                # used.
                # pylint: disable-next=import-outside-toplevel
                import numpy as np

                mats, ids = [], []
                for fp in sorted(
                    glob.glob(os.path.join(shards, "corpus.shard*_of_*.pkl"))
                ):
                    with open(fp, "rb") as shard_file:
                        arr, dids = pickle.load(shard_file)
                    arr = np.asarray(arr, dtype=np.float32)
                    n = np.linalg.norm(arr, axis=1, keepdims=True)
                    n[n == 0] = 1.0
                    mats.append(arr / n)
                    ids.extend(str(d) for d in dids)
                if not mats:
                    raise FileNotFoundError(f"no dense shards in {shards}")
                # the reference retriever's index: exact inner product
                # Optional data dependencies load only when this feature is
                # used.
                # pylint: disable-next=import-outside-toplevel
                import faiss

                emb = np.concatenate(mats, axis=0)
                index = faiss.IndexFlatIP(emb.shape[1])
                index.add(emb)
                _dense = (index, ids)
    return _dense


def _dense_search(q: str, k: int) -> list[tuple[str, float]]:
    # Optional data dependencies load only when this feature is used.
    # pylint: disable-next=import-outside-toplevel
    import numpy as np

    mat, ids = _dense_index()
    for attempt in range(5):
        try:
            r = httpx.post(
                DENSE_EMBED_URL,
                json={
                    "model": DENSE_EMBED_MODEL,
                    "input": [DENSE_QUERY_PROMPT + q],
                },
                timeout=60.0,
                trust_env=False,
            )
            r.raise_for_status()
            v = np.asarray(r.json()["data"][0]["embedding"], dtype=np.float32)
            break
        # External retrieval failures become tool observations, not actor
        # failures.
        # pylint: disable-next=broad-exception-caught
        except Exception:
            _LOGGER.debug("Dense retrieval request failed", exc_info=True)
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    v = v / (np.linalg.norm(v) or 1.0)
    scores, idx = mat.search(v[None, :], k)
    return [(ids[i], float(sc)) for sc, i in zip(scores[0], idx[0]) if i >= 0]


def prewarm() -> None:
    """Load the shared retrieval index before starting worker threads."""
    _, store, (encode, _) = _lazy()
    with _store_lock:
        store.get("1")
    with _tok_lock:
        encode("warm")
    if RETRIEVER == "dense":
        _dense_index()


def _get_doc(store, docid: str):
    with _store_lock:
        return store.get(docid)


def _encode(encode, text: str):
    with _tok_lock:
        return encode(text)


def _decode(decode, ids):
    with _tok_lock:
        return decode(ids)


def load_tasks(name: str = "tasks.jsonl") -> list[dict]:
    """Load prepared BrowseComp tasks from the configured build directory."""
    path = os.path.join(_build_dir(), name)
    with open(path, encoding="utf-8") as task_file:
        return [json.loads(line) for line in task_file if line.strip()]


# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
TOOLS_DOC = """Tools. Call exactly one per turn, written as the tool name followed by JSON:

  search {"query": "...", "k": 10}
      Search the corpus. Returns up to k results, each with a docid, a score and a
      snippet (the head of the document). k is capped at 20.

  get_document {"docid": "12345", "start_line": 1, "num_lines": 150}
      Read a window of one document. Long windows are cut; ask for a later
      start_line to continue.

  finish {"answer": "..."}
      Submit the final answer and end the task. Keep the answer as short as
      possible -- just the entity, number or phrase asked for."""
# pylint: enable=line-too-long


class BCPEnv:
    """Retrieval tools driven by text tool calls."""

    def __init__(self, task: dict, max_calls: int = MAX_TOOL_CALLS) -> None:
        """Create an episode over one task with a fixed tool-call budget."""
        self.task = task
        self.max_calls = max_calls
        self.n_calls = 0
        self.answer: str | None = None
        self.done = False

    @property
    def question(self) -> str:
        """Return the question presented to this episode."""
        return self.task["question"]

    # ------------------------------------------------------------------- tools
    def _search(self, args: dict) -> str:
        bm25, store, (encode, decode) = _lazy()
        q = str(args.get("query") or "").strip()
        if not q:
            return "search error: empty query"
        k = max(1, min(int(args.get("k") or TOPK_DEFAULT), 20))
        hits = (
            _dense_search(q, k) if RETRIEVER == "dense" else bm25.search(q, k=k)
        )
        if not hits:
            return "search returned no results."
        out = []
        for docid, score in hits:
            d = _get_doc(store, docid)
            snippet = _decode(
                decode, _encode(encode, d["text"] if d else "")[:SNIPPET_TOKENS]
            )
            out.append(
                {"docid": docid, "score": round(score, 3), "snippet": snippet}
            )
        return json.dumps(out, ensure_ascii=False, indent=2)

    def _get_document(self, args: dict) -> str:
        _, store, (encode, decode) = _lazy()
        docid = str(args.get("docid") or "").strip()
        d = _get_doc(store, docid)
        if d is None:
            return f"get_document error: no document with docid {docid!r}"
        lines = d["text"].split("\n")
        start = max(1, int(args.get("start_line") or 1))
        n = max(1, min(int(args.get("num_lines") or DOC_WINDOW), 400))
        seg = lines[start - 1 : start - 1 + n]
        if not seg:
            return (
                f"get_document {docid}: start_line {start} is past the end "
                f"({len(lines)} lines)."
            )
        body = "\n".join(f"{start + i}\t{ln}" for i, ln in enumerate(seg))
        ids = _encode(encode, body)
        cut = ""
        if len(ids) > PAGE_TOKENS:
            body = _decode(decode, ids[:PAGE_TOKENS])
            cut = (
                f"  [window cut at {PAGE_TOKENS} "
                f"tokens; ask for a later start_line]"
            )
        return (
            f"get_document {docid} (lines {start}-{start + len(seg) - 1} of "
            f"{len(lines)}){cut}\nurl: {d["url"]}\n{body}"
        )

    def step(self, action: str) -> str:
        """Execute one text tool call and return the observation."""
        name, args, err = parse_tool_call(action)
        if err:
            return err
        self.n_calls += 1
        if name == "finish":
            self.answer = str(args.get("answer") or "").strip()
            self.done = True
            return f"Submitted: {self.answer}"
        try:
            if name == "search":
                obs = self._search(args)
            elif name == "get_document":
                obs = self._get_document(args)
            else:
                self.n_calls -= 1
                return (
                    f"error: unknown tool {name!r}. "
                    f"Use search, get_document or finish."
                )
        # External retrieval failures become tool observations, not actor
        # failures.
        # pylint: disable-next=broad-exception-caught
        except Exception as exc:
            _LOGGER.debug("BrowseComp tool failed", exc_info=True)
            obs = f"{name} error: {type(exc).__name__}: {exc}"
        if self.n_calls >= self.max_calls and not self.done:
            obs += (
                f"\n[{self.n_calls}/{self.max_calls} tool calls used. "
                f"Submit an answer with finish soon.]"
            )
        return obs


_CALL_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(\{.*\})?\s*$", re.DOTALL
)


_TOOL_WRAP = re.compile(
    r"</?tool_call>|</?function_call>|</?tool>", re.IGNORECASE
)


def parse_tool_call(action: str) -> tuple[str, dict, str | None]:
    """Parse `name {json}`."""
    action = _TOOL_WRAP.sub("", action or "").strip()
    action = re.sub(
        r"^>\s*", "", action
    )  # the ReAct prompt marker, echoed back
    if not action:
        return "", {}, 'error: no tool call. Write e.g. search {"query": "..."}'
    m = _CALL_RE.match(action)
    if not m:
        # Tolerate a call with trailing prose: take the name and the first
        # {...}.
        m2 = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)", action)
        brace = action.find("{")
        if not m2 or brace < 0:
            return (
                "",
                {},
                (
                    f"error: could not read a tool call from {action[:80]!r}. "
                    f"Write the tool name followed by JSON."
                ),
            )
        name, blob = m2.group(1), action[brace : action.rfind("}") + 1]
    else:
        name, blob = m.group(1), m.group(2)
    if not blob:
        return name, {}, None
    try:
        args = json.loads(blob)
    except (TypeError, ValueError):
        try:  # single quotes are the usual slip
            args = json.loads(blob.replace("'", '"'))
        except (TypeError, ValueError):
            return (
                name,
                {},
                (f"error: {name} arguments are not valid JSON: {blob[:120]!r}"),
            )
    if not isinstance(args, dict):
        return name, {}, f"error: {name} arguments must be a JSON object"
    return name, args, None
