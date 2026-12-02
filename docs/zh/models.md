# 模型检查点与推理服务

[English](../models.md) | **简体中文**

| CLI 标识 | Hugging Face 仓库 | 锁定版本（Revision） | 服务端模型名 |
| --- | --- | --- | --- |
| `qwen36` | `Qwen/Qwen3.6-27B-FP8` | `e89b16ebf1988b3d6befa7de50abc2d76f26eb09` | `Qwen3.6-27B` |
| `qwen38` | `Qwen/Qwen3.8-27B-FP8` | `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a` | `Qwen3.8-27B` |

上述检查点定义于 `benchmarks/configs/models.json`。请保留目录名的 `-FP8` 后缀（推理时使用 BF16 计算精度并不会改动磁盘存储的 FP8 权重）。

## 下载模型检查点

使用安装了 `huggingface_hub` 的 Python 3.10+ 环境。无论是源码检出还是 wheel 安装，均可通过资源根目录调用下载脚本：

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

下载脚本与推理启动脚本的 `--output-dir` 默认均为当前工作目录下的 `./models`；用于共享存储时建议显式传入绝对路径。

可通过 `--model qwen36` 或 `--model qwen38` 单独下载单个检查点。下载过程强制锁定上述提交哈希并遵循常规 Hugging Face 认证环境变量；请同时为目标检查点目录与 Hub 缓存预留充足磁盘空间。

若目标路径已存在（包括空目录或符号链接），下载器会拒绝执行，不支持覆盖或断点续传。下载失败后请先检查并清理残留目录，或改用全新输出根目录重试；指定 `--model all` 时若第二个模型失败，已完成的第一个模型目录会完整保留。

若仅需查看模型元数据与分词器而不下载权重文件，可指定独立的输出目录：

```sh
python "$RELEASE_ROOT/scripts/download_models.py" --model all \
  --output-dir /tmp/qwen-metadata --metadata-only
python "$RELEASE_ROOT/scripts/validate_model.py" --model qwen36 \
  --model-dir /tmp/qwen-metadata/Qwen/Qwen3.6-27B-FP8 --metadata-only
```

`--metadata-only` 产物不能用于启动推理服务；`--dry-run` 不会发起任何网络请求或磁盘写入。

## 校验已下载检查点

下载器会自动核验模型架构、FP8 量化配置、分词器、对话模板、权重分片索引、分片完整性以及上游文件大小与 Git/LFS 摘要。离线校验则会对照保存的清单重新计算本地文件哈希：

```sh
python "$RELEASE_ROOT/scripts/validate_model.py" --model qwen36 \
  --model-dir "$MODEL_DIR/Qwen3.6-27B-FP8"
```

完整模型检查点必须匹配完整清单。请将清单文件与检查点一同妥善保存并防止意外篡改；全量校验会顺序读取清单中的全部权重分片，可能占用较高存储读带宽。

## 纳管本地已有检查点

若本地已有模型权重但缺少 `download_manifest.json`，可使用 `adopt_model.py` 纳管。执行前请先停止对该目录的一切写入操作。纳管脚本会拉取官方锁定版本元数据并对本地文件逐一计算哈希，期间不下载权重也不修改原有文件；若缺少上游摘要、文件哈希不匹配或混入非预期的检查点文件，均会被直接拒绝，且绝不会覆盖已存在的清单文件。

对于共享或只读权重目录，可将生成的校验清单保存到独立的持久化目录：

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

输出路径的父目录必须预先存在。未指定 `--manifest-output` 时，脚本默认在检查点目录内写出 `download_manifest.json`。使用外部清单时，请在校验与启动服务时通过 `--manifest` 显式传入。`--dry-run` 不执行联网或权重读取；实际纳管与后续校验均会完整读取一遍全部权重文件，在检查结束前请勿向目录写入数据。

## 启动推理服务

请准备兼容上述模型架构、FP8 权重及工具/推理解析器参数的 CUDA / PyTorch / SGLang 环境，并申请经授权分配的 4 张空闲 GPU（切勿凭空假定设备编号空闲），通过 `--python` 指定该环境的解释器：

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

若使用纳管的外部权重清单，请追加 `--manifest "$MANIFEST_DIR/qwen36.json"`；部署 Qwen3.8 时改为 `--model qwen38` 及对应清单。同时部署多个模型服务时请分配互不重叠的 GPU 设备与监听端口。

启动封装脚本会在拉起服务前先校验检查点完整性；`--dry-run` 仅打印启动命令。`--gpus` 要求传入 4 个互不相同的 GPU 编号；省略该参数时沿用调度系统设置的 `CUDA_VISIBLE_DEVICES`。默认绑定 `127.0.0.1`，如需跨节点访问请显式设置 `--host` 并配合网络层访问控制。

默认推理配置为：TP=4、DP=1、上下文长度 262144、静态显存占比 0.8、最大并发运行请求数默认 64（高并发场景可传 `--max-running-requests 128`）、Mamba 缓存 320、BF16 计算精度、FP8 量化、`qwen3_coder` 工具解析器、`qwen3` 推理解析器，并开启指标采集。脚本启用了 `--trust-remote-code`，请提前审阅检查点代码并做好运行环境隔离。[BrowseComp-Plus 上下文窗口门控](context-windows.md)会在不降低共享推理服务 262,144 上限的前提下，单独对 BrowseComp-Plus 请求强制执行 131,072 token 窗口约束。

## SM80（A100 / A800）部署说明

在不支持原生硬件 FP8 GEMM 的 SM80 架构 GPU 上，可通过基于 BF16 激活的 FP8 仅权重 Marlin 内核（`SGLANG_FORCE_FP8_MARLIN=1`）部署锁定的 `-FP8` 检查点。论文参考运行环境采用 SGLang 提交 `bff3f6ae7e47ae7faf330880c0aa232910ff0140` 搭配 Torch `2.14.1+cu130`。正式启动大规模评测矩阵前，请先在已分配的 4 卡上验证 TP4 正常拉起并完成一次真实补全请求验证。
