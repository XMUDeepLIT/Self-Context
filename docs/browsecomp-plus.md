# BrowseComp-Plus data and retrieval

**English** | [简体中文](zh/browsecomp-plus.md)

Prepare the 830-query test set and its 100,195-document corpus locally. Queries,
answers, corpus files, tokenizers, and indexes are downloaded separately. Keep
decrypted benchmark material private and follow the upstream licenses and notices.

Sources: [dataset](https://huggingface.co/datasets/Tevatron/browsecomp-plus),
[corpus](https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus),
[code and citation](https://github.com/texttron/BrowseComp-Plus).

## Prepare for the experiment launcher

Install the data dependencies in your active environment:

```sh
python -m pip install numpy==2.2.6 transformers==4.57.3 tokenizers==0.22.2 \
  pyarrow==25.0.0 huggingface-hub==0.36.2
```

Set `MODEL_STORAGE` to the parent of `Qwen/`: the tokenizer downloader appends
that directory. The launcher reads `$DATA_DIR/bcp/build` and
`$MODEL_DIR/Qwen3-8B`, then stages a run-owned retrieval environment.
Allow several GB of disk space and enough memory for index construction.

```sh
export DATA_DIR=/path/to/prepared/data
export MODEL_STORAGE=/path/to/local/models
export MODEL_DIR="$MODEL_STORAGE/Qwen"
RELEASE_ROOT="$(python -m self_context.resources)"

hf download Tevatron/browsecomp-plus --repo-type dataset \
  --revision 144cff8e35b5eaef7e526346aa60774a9deb941f \
  --local-dir "$DATA_DIR/bcp/bcp_queries" --include 'data/*.parquet' README.md
hf download Tevatron/browsecomp-plus-corpus --repo-type dataset \
  --revision b27b02bc3e45511b8b82a13e6f90ce761df726f6 \
  --local-dir "$DATA_DIR/bcp/bcp_corpus" --include 'data/*.parquet' README.md
python "$RELEASE_ROOT/scripts/download_tokenizers.py" \
  --tokenizer retrieval --output-dir "$MODEL_STORAGE"
python "$RELEASE_ROOT/scripts/prepare_bcp.py" --data-dir "$DATA_DIR/bcp"
python "$RELEASE_ROOT/scripts/check_bcp.py" --build "$DATA_DIR/bcp/build" \
  --tokenizer "$MODEL_DIR/Qwen3-8B" --scan-corpus --trusted-index
```

For an existing tokenizer, replace the download command with:

```sh
python "$RELEASE_ROOT/scripts/download_tokenizers.py" --tokenizer retrieval \
  --verify-dir "$MODEL_DIR/Qwen3-8B"
```

Preparation checks input parquet digests, decrypts queries, writes the corpus and
its offsets, emits all 830 tasks in integer query-ID order, and builds BM25.
Reference runs and gold-document screening are not required. Use `tasks830.jsonl`.

The build directory contains:

```text
corpus.jsonl
corpus_offsets.json
queries.jsonl
tasks830.jsonl
bm25.pkl
```

`--stage queries|corpus|tasks|index` runs one preparation stage. Existing outputs
are protected; `--force` permits replacement. After a failed build, remove partial
artifacts or rebuild with `--force` before using them. The checker validates task
identity, tokenizer files, corpus size and offsets, and index presence.
`--scan-corpus` traverses corpus records; `--trusted-index` loads and checks BM25.
**Pickles execute code: load only an index you built or independently trust.**

## Direct runtime setup

For direct harness commands, point `BCP_ROOT/data/build` at the prepared build and
use the bundled retrieval modules. For example, create a separate runtime root:

```sh
export BCP_ROOT=/path/to/new/bcp-runtime
mkdir -p "$BCP_ROOT/data"
ln -s "$RELEASE_ROOT/benchmarks/vendor/bcp/src" "$BCP_ROOT/src"
ln -s "$DATA_DIR/bcp/build" "$BCP_ROOT/data/build"
export TEP_TOKENIZER="$MODEL_DIR/Qwen3-8B"
export BCP_RETRIEVER=bm25
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

Set `TEP_TOKENIZER` before importing the runtime or calling a tool. The retrieval
budget tokenizer is Qwen3-8B, separate from the actor tokenizer. The experiment
launcher performs this runtime staging automatically.

## Retrieval settings

BM25 uses lowercased `[a-z0-9]+` tokens, a stopword filter, and excludes words of
24 or more characters. Indexing uses `k1=0.9`, `b=0.4`, up to 4,000 lexical tokens
per document, and float32 posting weights and lengths.

| Tool setting | Default | Caller range |
| --- | --- | --- |
| Search results | 10 | 1–20 |
| Search snippet | 512 tokens | ,  |
| Document window | 150 lines | 1–400 |
| Document page cap after line numbering | 4,000 tokens | ,  |

Snippet and page limits use the Qwen3-8B tokenizer with
`add_special_tokens=False`. The indexing cap counts lexical tokens separately.
See [context windows](context-windows.md) for actor request limits.
