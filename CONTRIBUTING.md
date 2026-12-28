# 参与开发

从[对应规格](docs/specs/README.md)开始。先明确要改的行为和限制，补能区分新旧行为的测试，再改实现。提交前逐条核对受影响的规则、调用方和测试。修改报告写清检查结果、失败项和没有验证的部分。

## 工程约定

- 文档、代码注释、网页报告和终端输出都用简洁、完整、清晰的句子。删去不提供信息的修饰。
- 排查问题时从第一性原理出发。根据预期行为和实际结果，列出可能的底层原因。设计能区分这些原因的检查，先用结果确定原因，再从源头修正并加回归测试。不要用特判掩盖错误。
- 用 Python 3.12 或更高版本，uv 管理环境，hatchling 构建。依赖以 `pyproject.toml` 为准，随依赖变化提交 `uv.lock`。
- 文件、类和函数开头用一两句中文说明用途。公开函数写类型标注，物理公式注明出处。Pyright 用 standard 模式。
- 遵守[模块依赖方向](docs/architecture.md)。同一条规则只在负责的模块完整说明，重要决定另记背景、决定、理由和代价。实验过程与结果放在 [research](docs/research/README.md)。
- 随机抽样基于种子和病例编号，续跑要能复现一次跑完的结果。记录设置、环境、计算机型号和各步耗时。物理改动涉及波形时隔离新旧版本，不能混用案例库和权重。
- 默认测试用合成数据，离线、CPU 运行，目标在 3 分钟内完成。真实网格与试验组另测。除[单人报告的随包模型和示例](docs/data.md)外，不提交模型和运行产物。不得提交病人记录、逐人标签、逐人预测或本机研究底稿。
- [终考资料](study/README.md)按原样保留。不要重开评分，也不要用这批病人验证下一版。

## 运行检查

在仓库根目录执行。文档改动先跑第一组。实现改动再跑相关单元测试，提交前检查直接调用方。

```sh
uv sync --locked --python 3.12
uv run pytest tests/test_docs.py
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
```

本地已备齐对应数据和产物后，按需运行以下检查。准备顺序见[运行指南](docs/guides/run.md)。最后一项只核对演练记录。

```sh
uv run pytest -m realdata
uv run python checks/check.py physics
uv run python checks/check.py inference
uv run python checks/check.py audit
uv run python checks/check.py alarm
uv run python checks/check.py study
```

物理和推断检查有不通过项时返回非零。是否允许继续看[物理规格](docs/specs/physics.md)。研究成绩未达标必须保留原值和原标准。错误分析与报警检查报告比较结果，不设成绩门槛。

## 提交

用 `type(scope): subject`，例如 `docs(signal): 说明分拍宽度和评分宽度的区别`。标题写出行为变化。正文列出涉及的规则编号、验证命令和结果。根 README 不超过 120 行，新文档每份不超过 250 行，图用中文节点的 Mermaid。测试引用只写函数名，源码路径用行内代码。
