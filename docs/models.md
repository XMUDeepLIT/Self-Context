# Model checkpoints and serving

| CLI key | Hugging Face repository | Pinned revision | Service name |
| --- | --- | --- | --- |
| `qwen36` | `Qwen/Qwen3.6-27B-FP8` | `e89b16ebf1988b3d6befa7de50abc2d76f26eb09` | `Qwen3.6-27B` |
| `qwen38` | `Qwen/Qwen3.8-27B-FP8` | `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a` | `Qwen3.8-27B` |

`benchmarks/configs/models.json` defines these checkpoints. Keep the `-FP8` directory suffix;
BF16 compute dtype does not convert the stored FP8 weights.

## Download

Use Python 3.10+ with `huggingface_hub`. Scripts are available in source and wheel
installations through the resource root:

```sh
python -m pip install huggingface_hub
RELEASE_ROOT="$(python -m self_context.resources)"
export MODEL_STORAGE=/path/to/local/models
export MODEL_DIR="$MODEL_STORAGE/Qwen"
python "$RELEASE_ROOT/scripts/download_models.py" --model all \
  --output-dir "$MODEL_STORAGE" --dry-run
python "$RELEASE_ROOT/scripts/download_models.py" --model all \
  --output-dir "$MODEL_STORAGE"
```

Both download and serving helpers default `--output-dir` to `./models` in the
current working directory. Prefer an explicit absolute path for shared storage.

Use `--model qwen36` or `--model qwen38` for one checkpoint. Downloads use the pinned
revision and normal Hugging Face authentication settings. Allow space for both
checkpoint files and the Hub cache.

The helper refuses existing destinations, including empty directories and
symlinks. It does not overwrite or resume. Inspect and remove partial output
explicitly, or choose a new root after a failed download. With `--model all`, a
completed first checkpoint remains if the second fails.

To inspect metadata and tokenizers without weights, use a separate output root:

```sh
python "$RELEASE_ROOT/scripts/download_models.py" --model all \
  --output-dir /tmp/qwen-metadata --metadata-only
python "$RELEASE_ROOT/scripts/validate_model.py" --model qwen36 \
  --model-dir /tmp/qwen-metadata/Qwen/Qwen3.6-27B-FP8 --metadata-only
```

Metadata-only output cannot be served. `--dry-run` makes no requests or writes.

## Validate a download

The downloader checks architecture, FP8 configuration, tokenizer, chat template,
index, shard presence, and available upstream sizes and Git/LFS digests. Offline
validation rehashes files using the saved manifest:

```sh
python "$RELEASE_ROOT/scripts/validate_model.py" --model qwen36 \
  --model-dir "$MODEL_DIR/Qwen3.6-27B-FP8"
```

A full checkpoint requires a full manifest. Keep manifests with their checkpoint
and protect both from modification; validation reads every listed file and can
consume substantial storage bandwidth.

## Register existing checkpoints

For existing weights without `download_manifest.json`, use `adopt_model.py`.
Stop writers to the checkpoint first. Adoption fetches official pinned metadata
and hashes every selected file without downloading weights or modifying assets.
Missing upstream digests, mismatched files, and unexpected supported checkpoint
files are rejected. An existing manifest is never replaced.

For shared or read-only weights, save manifests in a separate persistent directory:

```sh
export MANIFEST_DIR=/path/to/model-manifests
mkdir -p "$MANIFEST_DIR"
python "$RELEASE_ROOT/scripts/adopt_model.py" --model qwen36 \
  --model-dir "$MODEL_DIR/Qwen3.6-27B-FP8" \
  --manifest-output "$MANIFEST_DIR/qwen36.json" --dry-run
python "$RELEASE_ROOT/scripts/adopt_model.py" --model qwen36 \
  --model-dir "$MODEL_DIR/Qwen3.6-27B-FP8" \
  --manifest-output "$MANIFEST_DIR/qwen36.json"
python "$RELEASE_ROOT/scripts/adopt_model.py" --model qwen38 \
  --model-dir "$MODEL_DIR/Qwen3.8-27B-FP8" \
  --manifest-output "$MANIFEST_DIR/qwen38.json"
python "$RELEASE_ROOT/scripts/validate_model.py" --model qwen36 \
  --model-dir "$MODEL_DIR/Qwen3.6-27B-FP8" --manifest "$MANIFEST_DIR/qwen36.json"
```

The output parent must exist. Without `--manifest-output`, adoption writes
`download_manifest.json` inside the checkpoint directory. Pass an external
manifest to validation and serving with `--manifest`. Dry-run performs no network
requests or checkpoint reads; actual adoption and subsequent validation each
read the checkpoint in full. Keep writers stopped until checking finishes.

## Serve

Install a CUDA/PyTorch/SGLang environment compatible with these checkpoints,
FP8 weights and the wrapper's parser options. Obtain an authorized allocation
of four suitable idle GPUs; never assume that device indices are free.
Use `--python` for that environment's interpreter.

```sh
: "${LEASED_GPU_IDS:?Set the four IDs from an actual authorized allocation}"
bash "$RELEASE_ROOT/scripts/serve_model.sh" --model qwen36 \
  --output-dir "$MODEL_STORAGE" --gpus "$LEASED_GPU_IDS" --port 8000 \
  --max-running-requests 128 --dry-run
# Only after checkpoint, runtime and live allocation checks:
bash "$RELEASE_ROOT/scripts/serve_model.sh" --model qwen36 \
  --output-dir "$MODEL_STORAGE" --gpus "$LEASED_GPU_IDS" --port 8000 \
  --max-running-requests 128
```

For adopted weights, append `--manifest "$MANIFEST_DIR/qwen36.json"`. To serve
Qwen3.8, select `--model qwen38` and its manifest. Use separate allocated GPUs
and ports for simultaneous services.

The wrapper validates the checkpoint before launch. Dry-run only prints commands.
`--gpus` requires four distinct device indices; when omitted, the scheduler's
`CUDA_VISIBLE_DEVICES` is retained. The default bind address is `127.0.0.1`;
use `--host` and network access controls for remote access.

Serving settings are TP 4, DP 1, context 262144, static memory fraction 0.8,
a default cap of 64 running requests, Mamba cache 320, BF16 compute, FP8 quantization,
`qwen3_coder` tool parser, and `qwen3` reasoning parser. Metrics are enabled.
The wrapper uses `--trust-remote-code`; review checkpoint code and isolate the
runtime appropriately. [BCP context gates](context-windows.md) apply the smaller
benchmark window without lowering the shared server's limit.

`--max-running-requests 128` selects the prepared request cap without changing
model sampling or benchmark grading. A request cap is not a measured throughput
claim or a guarantee of 128 simultaneous full-window contexts. Sandbox admission
and inference-server request limits are separate controls.

## SM80 preparation checks

The A100/A800 preparation pins SGLang source commit
`bff3f6ae7e47ae7faf330880c0aa232910ff0140` and Torch `2.14.1+cu130` in isolated
runtimes. Source identity is recorded independently of package version metadata:
the source archive reports `0.0.0.dev0` because it lacks Git metadata. Do not
relabel that as a verified development package version.

The reviewed SM80 path uses FP8 weight-only Marlin with BF16 activations,
including block-scale conversion. It does not provide native FP8 GEMM and does
not substitute a BF16 checkpoint. The prepared launch environment explicitly
sets `SGLANG_FORCE_FP8_MARLIN=1`. CPU import and CLI checks do not establish that
the full model, hybrid-attention kernels or TP4 inference work on the allocated
hardware. The four-host preparation passed CPU imports, CLI help and 14
model-verifier tests per host. The installed CLIs confirmed Mamba-cache support;
no GPU startup or inference was performed. Verify actual startup and a small
inference before reporting readiness.
Use Mamba-cache options only after the installed CLI confirms support, and
retain checkpoint hash, runtime, allocation and startup receipts.
