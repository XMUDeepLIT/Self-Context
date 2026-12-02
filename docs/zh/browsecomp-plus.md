# BrowseComp-Plus 数据与检索服务

[English](../browsecomp-plus.md) | **简体中文**

在本地准备包含 830 条查询的测试集及其 100,195 篇文档语料库。查询集、参考答案、语料文件、分词器与索引均单独下载构建。请妥善保护解密后的基准测试材料，勿公开泄露，并严格遵守上游许可证与版权声明。

上游来源：[测试集](https://huggingface.co/datasets/Tevatron/browsecomp-plus)、[文档语料库](https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus)、[源码与引用说明](https://github.com/texttron/BrowseComp-Plus)。

## 为实验启动器准备数据

在当前激活的环境中安装数据处理依赖：

```sh
python -m pip install numpy==2.2.6 transformers==4.57.3 tokenizers==0.22.2 \
  pyarrow==25.0.0 huggingface-hub==0.36.2
```

将 `MODEL_STORAGE` 设为 `Qwen/` 的父目录（分词器下载脚本会自动在其下创建 `Qwen/` 子目录）。实验启动器会读取 `$DATA_DIR/bcp/build` 与 `$MODEL_DIR/Qwen3-8B`，并为每次运行独立准备检索环境。请预留数 GB 磁盘空间及充足的内存以完成索引构建。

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

若本地已有检索分词器，可将下载命令替换为离线校验命令：

```sh
python "$RELEASE_ROOT/scripts/download_tokenizers.py" --tokenizer retrieval \
  --verify-dir "$MODEL_DIR/Qwen3-8B"
```

准备脚本会依次校验输入 parquet 文件摘要、解密查询集、写出语料库与字节偏移索引、按整数查询 ID 升序导出全部 830 个任务，并构建 BM25 索引。无需提供参考运行结果或金标文档筛查文件，评测直接使用 `tasks830.jsonl`。

构建完成后的 `build` 目录包含：

```text
corpus.jsonl
corpus_offsets.json
queries.jsonl
tasks830.jsonl
bm25.pkl
```

可通过 `--stage queries|corpus|tasks|index` 单独执行某一准备阶段。默认保护已有输出文件不予覆盖，传入 `--force` 方可替换。若构建中途失败，请先清理不完整的中间产物或加上 `--force` 重新构建。检查脚本会验证任务集合一致性、分词器文件、语料大小与偏移索引以及索引文件是否存在：`--scan-corpus` 遍历全部语料记录，`--trusted-index` 加载并核验 BM25 索引。**注意：`pickle` 反序列化可执行任意代码，请仅加载自己亲手构建或独立受信的索引文件。**

## 直接调用检索运行时

若直接手动调用运行框架命令，请将 `BCP_ROOT/data/build` 指向已构建好的 `build` 目录并挂载内置检索模块；例如新建一个独立的运行时根目录：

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

请在导入检索运行时或调用工具前设置 `TEP_TOKENIZER`。检索预算分词器固定为 `Qwen3-8B`，独立于行动模型分词器。主实验启动器会自动完成上述运行时目录组装。

## 检索参数设置

BM25 使用小写化的 `[a-z0-9]+` 词元、停用词过滤，并剔除长度达到或超过 24 个字符的词项；索引采用 `k1=0.9`、`b=0.4`、单篇文档最多保留前 4,000 个词法词元，并以 `float32` 存储倒排权重与文档长度。

| 工具参数 | 默认值 | 调用方可选范围 |
| --- | --- | --- |
| 搜索返回条数 | 10 | 1–20 |
| 搜索摘要片段上限 | 512 tokens | 固定 |
| 文档阅读窗口行数 | 150 行 | 1–400 |
| 添加行号后的文档单页上限 | 4,000 tokens | 固定 |

搜索摘要片段与单页文档 token 上限均使用 `Qwen3-8B` 分词器（`add_special_tokens=False`）计量；索引阶段的 4,000 上限则单独按词法词元计数。行动模型请求侧的上下文窗口限制详见[上下文窗口](context-windows.md)。
