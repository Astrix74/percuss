# 从源码运行

在仓库根目录执行命令。需要 Python 3.12 或更高版本、uv 和 Git。下面用 macOS 的终端和 CPU。只想检查安装或使用模拟示例时，按 [README](../../README.md) 运行即可，无需下载研究数据。只想核对真人成绩时，准备好数据后直接看[重算真人成绩](#5-重算真人成绩)。

## 安装和准备数据

```sh
uv sync --locked --python 3.12
uv run percuss fetch hearts torsos
```

`fetch` 比对 `src/percuss/sources.toml` 中的 MD5。文件完整时只校验，中断可重跑。首次安装和下载耗时取决于网络。本机已有依赖缓存，安装约 1 秒，`.venv/` 约 1.6 GB。校验现有心脏和躯干约 5 秒，`data/hearts/` 约 1.8 GB，`data/torsos/` 约 1.8 MB。

**训练命令也需要真人试验组。** 它用真人评价模型，网络参数只从模拟波形学习。先检查是否已有 `data/otva/pilot/` 下的 84 份 CSV 和 `data/otva/pilot_labels.csv`，合计约 140 MB。有这两项即可跳过真人下载。

确认[来源与许可](../data.md)后，用以下命令准备试验组。它会下载完整的心电图压缩包和诊断表，再按固定名单提取。140 MB 只包括提取结果，还要给原始文件留空间。

```sh
uv run percuss fetch otva
```

## 小规模试跑

```sh
uv run percuss build --single --patients 24 --jobs 1
uv run percuss train --single --jobs 1
```

用平均心脏和平均躯干生成 24 位虚拟病人，再训练一个模型。首次建库约 97 秒，训练和试验组评分约 54 秒。心脏和导联场缓存约 634 MB，试验组分拍约 10 MB，`runs/single-layerspeed-v4/` 约 4 MB。

检查 `runs/single-layerspeed-v4/train-24-paired/smoke.json` 是否生成。这个模型没有参加五折考试，也不能用于通用考场。

## 正式流程

以下时间和磁盘用量取自本机运行记录，主要计算在 Apple M1 Pro 上完成。正式建库、训练和检查默认最多用五个进程。每个躯干的场约需 1 GB 内存，内存不足时可加 `--jobs 1`。考场最多用四个进程。这些命令支持 `--data` 和 `--runs`，更换目录时前后保持一致。

### 1. 检查模拟器

```sh
uv run python -m checks physics
```

查看 `runs/check/physics.json`。`passed` 表示全部通过，任一项失败都返回非零。`eligible` 决定是否继续建库。若为假，先查失败原因。`use_sinus` 决定主模型是否使用正常心跳。各项标准见[物理规格](../specs/physics.md)。

本轮 21 项全部通过。复用已处理的网格时约 9 分钟。`runs/hearts/` 和 `runs/fields/` 分别约 1.6 GB、7.3 GB，`runs/physics/layerspeed-v4/` 约 33 MB。`runs/beats/sheet-*.png` 标出早搏和正常心跳，`runs/physics/layerspeed-v4/cohort/waveforms.png` 对比真人和模拟波形。

### 2. 建库、训练、检查推断

```sh
uv run percuss build
uv run percuss train
uv run python -m checks inference
```

- 建库约 56 分钟。默认生成 4500 位虚拟病人，与这轮研究相同。`runs/library-layerspeed-v4/` 含 18 万次早搏，连同训练结果约 585 MB。
- 训练约 35 分钟。库内 `train-4500-paired/` 约 79 MB。`ensemble/` 放主模型和校准参数，`pvc-only/ensemble/` 放只看早搏的对照。若物理检查决定主模型只看早搏，目录改为 `train-4500-pvc/`。后面的错误分析需要本轮双心跳模型和两倍误差设置。
- 推断检查只需几秒，汇总在 `runs/check/inference.json`。**本轮应看到五项通过四项，退出码为 1。** 模拟定位误差中位数为 12.2982 mm，要求不超过 12 mm。其余四项及对照见[推断规格](../specs/infer.md)。核对失败原因后，本轮保留该模型继续分析。

中断后重跑原命令即可。建库复用同版完整病例，训练从已完成的轮次继续。改变物理版本后不能混用波形和权重。各步耗时在 `runs/logs/`。

### 3. 分析错误，检查报警和调温

```sh
uv run python -m checks audit
uv run python -m checks alarm
```

第一条先核对五折原始概率，再改变模拟条件，约 82 分钟。第二条用额外种子训练模型并检查报警，训练约 34 分钟，计算信号与统计量另需约 4 分钟。两步共用 `runs/audit/layerspeed-v4/`，合计约 1.1 GB。调温参数在其中的 `alarm/coefficients.json`。

`runs/check/` 中的 `audit-tables.md` 和 `alarm-tables.md` 给出比较表，完整值在 `audit.json` 和 `alarm.json`。两项检查没有成绩门槛。如何判读见[错误分析规格](../specs/audit.md)。

### 4. 比较模型

```sh
uv run percuss bench --jobs 1
```

默认比较六种内置模型。`ensemble` 需要报警实验的额外权重。考场先核对 `cnn` 的预测与错误分析存档是否逐位相同。首次训练耗时取决于模型，本轮最多四个进程，最慢一折训练约 377 秒。六种模型的 `runs/bench/` 合计约 597 MB，本机单进程核对已有成绩约 12 秒。

已训练的模型和固定公式可以直接走[独立评测](benchmark.md)，用随包小样时无须上述训练和错误分析。复核历史六模型或新版评分见[复算记录](../research/bench-v2.md)。

逐模型查看各目录的 `card.json`，汇总见 `runs/check/bench-tables.md`。另见[接入自己的模型](add-a-model.md)。本机首次运行其中的示例约 43 秒，另占 132 MB，复用成绩约 4 秒。

### 5. 重算真人成绩

```sh
uv run python -m checks results
```

在 `data/otva/` 下放原始 `PVCVTRawECGData.zip` 和 `Diagnosis.xlsx` 即可。也可通过 `--archive` 和 `--diagnosis` 分别指定路径。程序先核对校验值，按固定名单从原始文件划分两组，不使用已提取的试验 CSV，不写逐人答案。不需要先跑训练。

- 基础项包括 `study/results.json` 中的主模型和简单对照、`docs/numbers.json` 中的事后汇总。浮点容差为 0.0001，人数、布尔值、名称和结构必须一致。
- 第 3、4 步的权重齐备后，分别检查六种训练方法和六模型汇总。缺权重会提示跳过。零退出码只保证已执行的比较全部通过。
- 2026 年 12 月的独立程序使用更严的容差，有一项超差，见[原记录](../../study/results.md#独立复算)。不能用今天的比较替代当时的复核。

### 重画和重新计算

两条文献比较命令还会与[存档](../research/comparisons.json)逐项核对，基础命令只检查两条公式及子组，完整命令另查支持向量机和四组均值。结果包含对应方案校验值。

```sh
uv run python -m checks literature
uv run python -m checks literature-svm
uv run python -m checks gap
uv run python -m checks split-unit
uv run python -m checks pairs --archive data/otva/PVCVTRawECGData.zip --diagnosis data/otva/Diagnosis.xlsx
uv run python -m checks figures
uv run python -m checks paper
```

| 命令 | 额外输入与输出 |
|---|---|
| `literature` | 只需原始两份文件。历史左右人数一致后，计算两条论文公式，写 `runs/check/literature.json`。 |
| `literature-svm` | 另需正式 4500 人库。包括上项及支持向量机对照，写 `runs/check/literature-svm.json`。见[方案与比较](../research/comparisons.md)。 |
| `split-unit` | 只需两份公开原件，比较按人和按心搏分折。试验组始终在训练侧，只知道左右的人不参与部位分类。参数见 `--help`，逐拍结果在 `runs/origin/split-unit/`，汇总见 `docs/research/split-unit.json`。 |
| `gap` | 另需正式模拟库。合并两组真人查找差距，核对 `docs/numbers.json` 中的探索结果。 |
| `uv run python -m checks pairs` | 需五折模拟考试产物，显式提供两份文件才重算真人部分。省略参数时复用已公布的真人汇总。两种用法都会重写 `src/percuss/viewer/pairs.json`，改动后按[贡献指南](../../CONTRIBUTING.md)重建网页。 |
| `paper` | 从已公布的汇总生成 `paper/numbers.tex` 和中英文矢量图，生成时不需要 TeX。排版见[论文说明](../../paper/README.md)。 |
| `figures` | 从现有汇总重画图 2–4，图 1 还需要平均心脏缓存、原始网格与躯干、正式训练的 atlas 和 `viewer/explore.bin`。需要中文字体和可用的离屏渲染环境。覆盖 `docs/figures/` 中四张图。 |

## 运行目录里有什么

`runs/` 和 `data/` 都不进仓库。`data/` 是下载的原件和提取出的试验组。`runs/` 里只有 `cache/` 和 `logs/` 可以随时删除，下表的内容删除后要用命令重新计算，表后列出的早期文件不能删除。

| 目录 | 内容 | 约占空间 | 删除后怎样得到 |
|---|---|---|---|
| `fields/`、`hearts/` | 25 个躯干和平均躯干的导联场，处理好的心脏网格 | 8.9 GB | `checks physics` 或 `percuss build` |
| `library-layerspeed-v4/` | 正式模拟库和第一阶段的训练结果 | 585 MB | `percuss build`、`percuss train` |
| `audit/` | 改变模拟条件后的波形、预测和对照权重 | 1.1 GB | `checks audit`、`checks alarm` |
| `bench/` | 六种内置模型的五折权重和预测 | 597 MB | `percuss bench` |
| `models/` | ECGFounder 的公开权重 | 471 MB | `checks origin` 核对校验值，下载地址见[架构说明](../architecture.md) |
| `origin/` | origin-v5 的训练产物、外折预测和按人与按心搏分组的逐拍结果 | 97 MB | `checks origin`、`origin-shuffle`、`origin-final`、`split-unit` |
| `cause/` | 成因分析用的配对波形 | 74 MB | `checks cause` |
| `physics/`、`beats/`、`check/` | 物理检查的波形、试验组分拍和各项检查的汇总 | 50 MB | 对应的检查命令，`check/` 里的早期文件除外 |
| `paper/` | 两版论文的 PDF | 1 MB | [论文说明](../../paper/README.md) |

[检验协议和冻结清单](../../study/README.md)引用了第一阶段的早期文件。它们是当时选择版本和固定规则的依据，现在的程序不会重新生成，所以按记录里的路径留在本机，约 58 MB。

- `check/` 里的 `report-*.md`、`protocol-*-before.md`、`inference-3000.json`、`inference-4500.json`、`inference-pre-sinus.json` 和 `physics-openentry.json`
- `library/`、`library-endocardium-v2-base/`、`rehearsal/`、`study-fit/` 和 `placement-confirm.log`
