#!/usr/bin/env bash
# Validate local weights, then serve one independent four-GPU model replica.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: serve_model.sh --model qwen36|qwen38 [--output-dir DIR] [--host HOST]
                      [--port PORT] [--gpus 0,1,2,3] [--python PYTHON]
                      [--manifest PATH] [--max-running-requests POSITIVE_INT] [--dry-run]
Defaults: ./models, 127.0.0.1, port 8000, python3, max-running-requests 64.
--max-running-requests sets the request cap (decimal integer, 1..2147483647).
--gpus explicitly sets CUDA_VISIBLE_DEVICES; otherwise the current environment is used.
--manifest supplies an external validation manifest; default: checkpoint/download_manifest.json.
--dry-run prints validation/serving commands without checking files, importing SGLang, or starting a server.
EOF
}

model=
checkpoint_root=models
host=127.0.0.1
port=8000
python=python3
dry_run=false
gpus=
set_gpus=false
manifest=
max_running_requests=64

while (($#)); do
    case "$1" in
        --help|-h)
            usage
            exit 0
            ;;
        --dry-run)
            dry_run=true
            shift
            ;;
        --model|--output-dir|--host|--port|--gpus|--python|--manifest|--max-running-requests)
            if (($# < 2)); then
                echo "Missing value for $1" >&2
                exit 2
            fi
            case "$1" in
                --model) model=$2 ;;
                --output-dir) checkpoint_root=$2 ;;
                --host) host=$2 ;;
                --port) port=$2 ;;
                --max-running-requests) max_running_requests=$2 ;;
                --gpus)
                    gpus=$2
                    set_gpus=true
                    ;;
                --python) python=$2 ;;
                --manifest)
                    manifest=$2
                    if [[ -z "$manifest" ]]; then
                        echo 'Empty manifest path' >&2
                        exit 2
                    fi
                    ;;
            esac
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

# Bound the decimal value before arithmetic, imports, or checkpoint validation.
if ! [[ "$max_running_requests" =~ ^[0-9]+$ && ${#max_running_requests} -le 10 ]] ||
    ! ((10#$max_running_requests >= 1 && 10#$max_running_requests <= 2147483647)); then
    echo 'Invalid --max-running-requests: expected an integer in 1..2147483647' >&2
    exit 2
fi

case "$model" in
    qwen36) model_name=Qwen3.6-27B ;;
    qwen38) model_name=Qwen3.8-27B ;;
    *)
        echo 'Choose --model qwen36 or qwen38' >&2
        exit 2
        ;;
esac

if ! [[ "$port" =~ ^[0-9]+$ && ${#port} -le 5 ]] ||
    ! ((10#$port >= 1 && 10#$port <= 65535)); then
    echo 'Invalid port' >&2
    exit 2
fi
if $set_gpus; then
    if ! [[ "$gpus" =~ ^[0-9]+,[0-9]+,[0-9]+,[0-9]+$ ]]; then
        echo '--gpus requires four GPU indices' >&2
        exit 2
    fi
    IFS=, read -r first second third fourth <<< "$gpus"
    if ! [[ "$first" != "$second" && "$first" != "$third" &&
        "$first" != "$fourth" && "$second" != "$third" &&
        "$second" != "$fourth" && "$third" != "$fourth" ]]; then
        echo 'GPU indices must be distinct' >&2
        exit 2
    fi
fi

model_path="$checkpoint_root/Qwen/$model_name-FP8"
command=(
    "$python" -m sglang.launch_server
    --trust-remote-code --model-path "$model_path"
    --served-model-name "$model_name"
    --tp 4 --dp 1 --context-length 262144 --mem-fraction-static 0.8
    --max-running-requests "$max_running_requests" --max-mamba-cache-size 320
    --dtype bfloat16 --quantization fp8 --tool-call-parser qwen3_coder
    --reasoning-parser qwen3 --enable-metrics --log-level info
    --log-level-http warning --host "$host" --port "$port"
)
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
validation=(
    "$python" "$script_dir/validate_model.py"
    --model "$model" --model-dir "$model_path"
)
if [[ -n "$manifest" ]]; then
    validation+=(--manifest "$manifest")
fi
if $dry_run; then
    printf '# Offline validation (not executed):\n'
    printf '%q ' "${validation[@]}"
    printf '\n'
    if $set_gpus; then
        printf 'CUDA_VISIBLE_DEVICES=%q ' "$gpus"
    fi
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi

"${validation[@]}"
if $set_gpus; then
    export CUDA_VISIBLE_DEVICES="$gpus"
fi
unset PYTHONPATH RAY_ADDRESS
export PYTHONDONTWRITEBYTECODE=1
exec "${command[@]}"
