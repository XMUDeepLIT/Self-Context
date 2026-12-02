# Datasets and auxiliary tokenizers

**English** | [简体中文](zh/datasets.md)

Prepare each benchmark using its guide:
[BrowseComp-Plus](browsecomp-plus.md), [Terminal-Bench 2.1](terminal-bench.md),
and [QwenClawBench](qwenclawbench.md). Actor checkpoints are covered in
[models](models.md).

## Tokenizer roles

| Role | Repository and pinned revision | Environment variable |
| --- | --- | --- |
| BCP snippet and document-page budgets | `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218` | `TEP_TOKENIZER` |
| Context-Folding bookkeeping and fold decisions | `Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28` | `SELF_CONTEXT_FOLDING_BOOKKEEPING_TOKENIZER` |

These downloads contain tokenizer assets, not model weights. Neither model is
used for inference. The bookkeeping tokenizer differs from the actor tokenizer;
changing it changes token counts and fold boundaries. Set its variable before
importing a folding runner.

## Download

Install `huggingface-hub`. Use the parent of `Qwen/` as `MODEL_STORAGE`; the helper
creates the subdirectories below it.

```sh
RELEASE_ROOT="$(python -m self_context.resources)"
export MODEL_STORAGE=/path/to/local/models
export MODEL_DIR="$MODEL_STORAGE/Qwen"
python "$RELEASE_ROOT/scripts/download_tokenizers.py" --tokenizer all --dry-run \
  --output-dir "$MODEL_STORAGE"
python "$RELEASE_ROOT/scripts/download_tokenizers.py" --tokenizer all \
  --output-dir "$MODEL_STORAGE"

export TEP_TOKENIZER="$MODEL_DIR/Qwen3-8B"
export SELF_CONTEXT_FOLDING_BOOKKEEPING_TOKENIZER="$MODEL_DIR/Qwen2.5-7B-Instruct"
export TOKENIZERS_PARALLELISM=false
```

Use `--tokenizer retrieval` or `--tokenizer folding_bookkeeping` to select one.
The helper downloads the seven files listed for each snapshot in
`benchmarks/configs/tokenizers.json`, including its license and embedded chat template.
It checks official pinned-revision metadata, sizes, and Git/LFS digests, then
writes `tokenizer_manifest.json` after completion.

Existing destinations, including dangling symlinks, are refused. Downloads do not
resume or overwrite; use a new output root after a failed transfer. The Hub cache
may hold another copy; set `HF_HOME` to relocate it.

## Verify existing assets

Verification reads the selected files against bundled official digests without
modifying the directory or reading any weights:

```sh
python "$RELEASE_ROOT/scripts/download_tokenizers.py" --tokenizer retrieval \
  --verify-dir /path/to/existing/Qwen3-8B
python "$RELEASE_ROOT/scripts/download_tokenizers.py" --tokenizer folding_bookkeeping \
  --verify-dir /path/to/existing/Qwen2.5-7B-Instruct
```

`--help`, `--dry-run`, and offline verification need only the standard library.
