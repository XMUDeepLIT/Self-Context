# 数据集与辅助分词器

[English](../datasets.md) | **简体中文**

请按各基准测试专题指南准备对应数据集：[BrowseComp-Plus](browsecomp-plus.md)、[Terminal-Bench 2.1](terminal-bench.md) 与 [QwenClawBench](qwenclawbench.md)。行动模型检查点的下载与校验详见[模型检查点与推理服务](models.md)。

## 分词器角色

| 用途角色 | Hugging Face 仓库与锁定版本 | 环境变量 |
| --- | --- | --- |
| BrowseComp-Plus 搜索摘要与文档单页预算计数 | `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218` | `TEP_TOKENIZER` |
| Context-Folding 记账与折叠决策 | `Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28` | `SELF_CONTEXT_FOLDING_BOOKKEEPING_TOKENIZER` |

上述下载内容仅包含分词器资产文件，不包含模型权重，且这两个模型均不用于推理生成。记账分词器与行动模型自身的分词器不同；更换分词器会改变 token 统计结果与折叠触发边界，因此务必在导入任何 Context-Folding 运行器之前设置该环境变量。

## 下载辅助分词器

安装 `huggingface-hub`，并将 `MODEL_STORAGE` 设为 `Qwen/` 的父目录（脚本会自动在其下创建对应子目录）：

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

也可通过 `--tokenizer retrieval` 或 `--tokenizer folding_bookkeeping` 单独下载其中一个。脚本会按 `benchmarks/configs/tokenizers.json` 所列清单下载每个快照对应的 7 个文件（含许可证与内嵌对话模板），校验官方锁定版本元数据、文件大小及 Git/LFS 摘要，并在完成后写出 `tokenizer_manifest.json`。

若目标路径已存在（包括悬空符号链接），脚本会直接拒绝执行，不支持断点续传或覆盖写入；若下载中断失败，请改用新的输出根目录重试。Hugging Face 缓存目录可能保留另一份副本，可通过设置 `HF_HOME` 调整缓存位置。

## 校验已有分词器资产

离线校验会对照内置官方摘要读取指定文件，不会修改目标目录，也不会读取任何模型权重文件：

```sh
python "$RELEASE_ROOT/scripts/download_tokenizers.py" --tokenizer retrieval \
  --verify-dir /path/to/existing/Qwen3-8B
python "$RELEASE_ROOT/scripts/download_tokenizers.py" --tokenizer folding_bookkeeping \
  --verify-dir /path/to/existing/Qwen2.5-7B-Instruct
```

`--help`、`--dry-run` 与离线 `--verify-dir` 仅依赖 Python 标准库即可运行。
