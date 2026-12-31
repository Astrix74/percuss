# 参与开发

从[对应规格](docs/specs/README.md)开始。先明确要改的行为和限制，补能区分新旧行为的测试，再改实现。提交前逐条核对受影响的规则、调用方和测试。修改报告写清检查结果、失败项和没有验证的部分。

## 工程约定

- 文档、代码注释、网页报告和终端输出都用简洁、完整、清晰的句子。删去不提供信息的修饰。
- 排查问题时从第一性原理出发。根据预期行为和实际结果，列出可能的底层原因。设计能区分这些原因的检查，先用结果确定原因，再从源头修正并加回归测试。不要用特判掩盖错误。
- 用 Python 3.12 或更高版本，uv 管理环境，hatchling 构建。依赖以 `pyproject.toml` 为准，随依赖变化提交 `uv.lock`。
- 文件、类和函数开头用一两句中文说明用途。公开函数写类型标注，物理公式注明出处。Pyright 用 standard 模式。
- 遵守[模块依赖方向](docs/architecture.md)。同一条规则只在负责的规格里完整说明，重要决定的理由和代价写进[架构](docs/architecture.md#为什么这样设计)，研究结论写进[研究记录](docs/research/README.md)。
- 随机抽样基于种子和病例编号，续跑要能复现一次跑完的结果。记录设置、环境、计算机型号和各步耗时。物理改动涉及波形时隔离新旧版本，不能混用案例库和权重。
- 默认测试用合成数据，离线、CPU 运行，目标在 3 分钟内完成。真实网格与试验组另测。除[随包模型和示例](docs/data.md)、离线页面及其参考数据外，不提交模型和运行产物。不得提交病人记录、逐人标签或逐人预测。
- [真人检验的记录](study/README.md)按原样保留。这批病人的答案已经公开，可以用来训练和比较模型。挑选必须在训练折内完成，成绩写作嵌套交叉验证，不能称为独立验证。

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

本地已备齐对应数据和产物后，按需运行以下检查。准备顺序见[运行指南](docs/guides/run.md)。最后两项从公开的原始记录重算真人成绩和部位差别，与 `study/` 和 `docs/numbers.json` 里的汇总逐项比较。汇总有变动时，用 `uv run python -m checks figures` 重画第一阶段报告的插图，它需要能显示中文的字体。

```sh
uv run pytest -m realdata
uv run python -m checks physics
uv run python -m checks inference
uv run python -m checks audit
uv run python -m checks alarm
uv run python -m checks results
uv run python -m checks gap
```

物理和推断检查有不通过项时返回非零。是否允许继续看[物理规格](docs/specs/physics.md)。研究成绩未达标必须保留原值和原标准。错误分析与报警检查报告比较结果，不设成绩门槛。

## 评测协议

改动任务或评分前先更新[协议](docs/specs/benchmark.md)和[独立答卷测试](tests/test_benchmark.py)。已记录的版本保持原始字节，改变规则时另建版本，不能用新结果覆盖历史记录。运行 [Bench 的复核命令](docs/research/bench-v2.md)时区分模拟、公开原件与旧版重放。仅做接口联调时可以使用[随包小样](docs/guides/benchmark.md)。

## 离线网页

使用现成的报告和运行默认测试都不需要 Node。修改前端时，使用 Node 24 和 pnpm 11.18.0。在仓库根目录运行以下命令。

```sh
pnpm --dir viewer install --frozen-lockfile --ignore-scripts
pnpm --dir viewer build
pnpm --dir viewer check
uv run playwright install chromium --only-shell
uv run pytest -m browser tests/test_viewer_browser.py tests/test_explore_browser.py tests/test_pairs_browser.py
```

提交前端源码和生成的 `src/percuss/viewer/report.html`、`src/percuss/viewer/explore.html`。持续集成只运行检查，不覆盖已提交文件。`check` 先检查类型，再将两份内存构建结果与已提交文件逐字节比较。浏览器测试只用模拟数据。默认用 Playwright 配套的 Chromium Headless Shell。三组测试共用一个浏览器进程，每项单独创建并关闭上下文。可设置 `PERCUSS_BROWSER=chrome` 对照本机 Chrome，macOS 上完整版 Chrome 即使没有打开页面也可能在退出时等待。用 `PERCUSS_SCREENSHOTS`、`PERCUSS_EXPLORE_SCREENSHOTS` 和 `PERCUSS_PAIRS_SCREENSHOTS` 分别指定报告、互动页面和部位比较的截图目录。

只有参考心脏或模拟数据变动时才需要重新生成 `viewer/reference.json`。先准备本地平均心脏原始压缩包、心室缓存和平均躯干，再运行 `uv run python -m checks reference`。重新构建模板后，用 `uv run pytest -m realdata tests/test_reference_realdata.py` 与重新计算的结果比较。

生成互动数据还需要训练时的 `runs/library-layerspeed-v4/train-4500-paired/atlas.npz`。在仓库根目录运行 `uv run python -m checks explore`，再构建两页。用 `uv run pytest -m realdata tests/test_explore_realdata.py` 重新计算并核对波形、激动时间和模型答案。

## 提交

用 `type(scope): subject`，例如 `docs(signal): 说明分拍宽度和评分宽度的区别`。标题写出行为变化。正文列出涉及的规则编号、验证命令和结果。根 README 不超过 120 行，新文档每份不超过 250 行，图用中文节点的 Mermaid。测试引用只写函数名，源码路径用行内代码。

## 目录和发行包

新增 Python 文件或改动类的位置、说明后，运行 `uv run python -m checks catalog` 更新[文件与类速查](docs/code-map.md)和[研究检查与测试速查](docs/code-map-checks.md)。冻结研究材料只读。历史数据上的新分析另写适用范围和评测方案，保留对照、失败及不可测人数。

| 内容 | 放在哪里 |
|---|---|
| 源码、测试、文档、实验方案和汇总结果 | Git 仓库 |
| 随包模型、校准参数和模拟示例 | Git 仓库，随安装包发布 |
| 原始心电图、诊断表、逐人标签和逐人预测 | 只在本机，仓库提供获取和重算的程序 |
| 第三方预训练权重 | 只在本机，文档写明下载地址和校验值 |
| 缓存、日志、案例库和训练过程 | `runs/`，只在本机 |

以下命令只在本机构建。使用新的输出目录和独立的虚拟环境，不要把工作副本或整个运行目录打进压缩包。

```sh
uv build --out-dir runs/release/dist
uv venv --python 3.12 runs/release/clean
uv pip install --python runs/release/clean/bin/python runs/release/dist/*.whl
uv run python -m checks distribution runs/release/dist runs/release/clean/bin/python
```

最后一步检查源码包和 wheel 的文件边界、许可文件和随包资源，再从独立工作目录运行模拟定位、互动页和离线出题。包里有什么、公开前要确认什么见[发布说明](docs/release.md)。
