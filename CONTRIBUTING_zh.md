# 贡献指南

[English](CONTRIBUTING.md) | **简体中文**

## 开发环境

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，随后运行：

```sh
uv sync --locked --extra data --group dev
make check
```

`uv` 会根据 `.python-version` 选择 Python 3.12（必要时自动下载 Python），并在项目本地创建 `.venv`。`data` 额外依赖组安装数据集处理库；`dev` 依赖组包含测试、构建、代码格式化与静态检查工具，以及离线测试使用的原生 Harbor SDK。上述命令不会启动任何模型服务或沙箱服务。

## 代码规范

请遵循 [Google Python 代码规范](https://google.github.io/styleguide/pyguide.html)。项目使用 Pyink（80 列行宽、4 空格缩进）、Ruff（Google 风格文档字符串）以及采用 `.pylintrc` 中 Google 配置的 Pylint。

```sh
make format
make format-check
make lint
make pylint
```

静态检查覆盖自研源码、脚本、测试、评测运行框架及基线适配层。上游代码快照保留其原始代码风格，并通过 `pyproject.toml` 中的路径规则排除。Pytest 测试函数无需在文档字符串中重复测试名。请在文档字符串中说明公开接口契约与副作用，并在注释中解释非显而易见的设计决策。

请将纯格式改动与提示词、解析器、上下文上限、采样参数或调用计费统计的改动分开提交。行为变更需补充针对性测试。严禁将凭据、私有工作区路径、模型权重或基准测试答案提交到补丁中。

## 依赖管理与测试

修改 `pyproject.toml` 中的依赖后，请运行 `uv lock` 并提交更新后的 `uv.lock`。使用 `uv sync --locked --extra data --group dev` 安装锁定的依赖版本。原生 CLM 与 Spell 运行环境独立于该开发环境，详见[基线配置指南](docs/zh/baselines.md)。

请按照[测试与验证](docs/zh/validation.md)中的说明运行离线测试与分发包检查。在线测试需要显式配置模型服务与沙箱环境。修改打包配置时，请从解压后的源码归档进行构建与测试，并将生成的 wheel 安装到全新环境中验证。

## 许可证

自研贡献代码采用 Apache-2.0 许可证。新增或修改内置第三方组件时，必须保留第三方源码引用、许可证文件与版权声明。CLM 仍受 CC BY-NC 4.0 约束，请勿将第三方代码重新标记为 Apache-2.0。

## 文档规范

请保持本地 Markdown 链接有效，方法名称与组件术语与论文严格对齐（例如历史管理 $\mathcal{T}$、图管理 $\mathcal{G}$、关键历史 $F_t$、工作图 $G_t$、原生历史 $H_t$），并明确区分源码目录运行命令与已安装 wheel 的资源发现方式（保持 `SELF_CONTEXT_ROOT` 未设置）。组件消融请通过 `ContextProfile` 配置实现，切勿维护平行的引擎副本。
