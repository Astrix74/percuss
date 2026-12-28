# 从源码运行

在仓库根目录执行命令。需要 Python 3.12 或更高版本、uv 和 Git。下面用 macOS 的终端和 CPU。只想确认环境可用时，完成前两节即可。真人终考已经结束，最后一节只介绍独立演练。

## 安装和准备数据

```sh
uv sync --locked --python 3.12
uv run percuss fetch hearts torsos
```

`fetch` 比对 `src/percuss/sources.toml` 中的 MD5。文件完整时只校验，中断可重跑。首次安装和下载耗时取决于网络。本机已有依赖缓存，安装约 1 秒，`.venv/` 约 1.6 GB。校验现有心脏和躯干约 5 秒，`data/hearts/` 约 1.8 GB，`data/torsos/` 约 1.8 MB。

**训练命令也需要真人试验组。** 它用真人评价模型，网络参数只从模拟波形学习。先检查是否已有 `data/otva/pilot/` 下的 84 份 CSV 和 `data/otva/pilot_labels.csv`，合计约 140 MB。有这两项即可跳过真人下载。

仅在没有锁定资料的全新复现环境中，确认[来源与许可](../data.md)后，才用以下命令准备试验组。它会下载完整的心电图压缩包和诊断表，再按固定名单提取。还要给原始文件留空间，140 MB 只包括提取结果。持有锁定资料的工作区不要运行这条命令。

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
uv run python checks/check.py physics
```

查看 `runs/check/physics.json`。`passed` 表示全部通过，任一项失败都返回非零。`eligible` 决定是否继续建库。若为假，先查失败原因。`use_sinus` 决定主模型是否使用正常心跳。各项标准见[物理规格](../specs/physics.md)。

本轮 21 项全部通过。复用已处理的网格时约 9 分钟。`runs/hearts/` 和 `runs/fields/` 分别约 1.6 GB、7.3 GB，`runs/physics/layerspeed-v4/` 约 33 MB。`runs/beats/sheet-*.png` 标出早搏和正常心跳，`runs/physics/layerspeed-v4/cohort/waveforms.png` 对比真人和模拟波形。

### 2. 建库、训练、检查推断

```sh
uv run percuss build --patients 4500
uv run percuss train
uv run python checks/check.py inference
```

- 建库约 56 分钟。必须显式指定 4500 人才能复现这轮研究，默认只有 3000 人。`runs/library-layerspeed-v4/` 含 18 万次早搏，连同训练结果约 585 MB。
- 训练约 35 分钟。库内 `train-4500-paired/` 约 79 MB。`ensemble/` 放主模型和校准参数，`pvc-only/ensemble/` 放只看早搏的对照。若物理检查决定主模型只看早搏，目录改为 `train-4500-pvc/`。后面的错误分析需要本轮双心跳模型和两倍误差设置。
- 推断检查只需几秒，汇总在 `runs/check/inference.json`。**本轮应看到五项通过四项，退出码为 1。** 模拟定位误差中位数为 12.2982 mm，要求不超过 12 mm。其余四项及对照见[推断规格](../specs/infer.md)。核对失败原因后，本轮保留该模型继续分析。

中断后重跑原命令即可。建库复用同版完整病例，训练从已完成的轮次继续。改变物理版本后不能混用波形和权重。各步耗时在 `runs/logs/`。

### 3. 分析错误，检查报警和调温

```sh
uv run python checks/check.py audit
uv run python checks/check.py alarm
```

第一条先核对五折原始概率，再改变模拟条件，约 82 分钟。第二条用额外种子训练模型并检查报警，训练约 34 分钟，计算信号与统计量另需约 4 分钟。两步共用 `runs/audit/layerspeed-v4/`，合计约 1.1 GB。调温参数在其中的 `alarm/coefficients.json`。

`runs/check/` 中的 `audit-tables.md` 和 `alarm-tables.md` 给出比较表，完整值在 `audit.json` 和 `alarm.json`。两项检查没有成绩门槛。如何判读见[错误分析规格](../specs/audit.md)。

### 4. 比较模型

```sh
uv run percuss bench --jobs 1
```

默认比较六种内置模型。`ensemble` 需要报警实验的额外权重。考场先核对 `cnn` 的预测与错误分析存档是否逐位相同。首次训练耗时取决于模型，本轮最多四个进程，最慢一折训练约 377 秒。六种模型的 `runs/bench/` 合计约 597 MB，本机单进程核对已有成绩约 12 秒。

逐模型查看各目录的 `card.json`，汇总见 `runs/check/bench-tables.md`。另见[接入自己的模型](add-a-model.md)。本机首次运行其中的示例约 43 秒，另占 132 MB，复用成绩约 4 秒。

## 可选的终考演练

演练只使用试验组和已生成的正式权重，模拟资料损坏、中断和重试。脚本会修改并提交副本中的代码，必须使用独立的 Git 仓库，且 Git 已配置提交身份。正式仓库带有 `study/results.json` 和 `study/frozen.json`，直接复制会触发已有成绩或冻结记录保护。

在完成错误分析后，从根目录执行下列命令。它只导出当前提交的文件，在导出时排除上述两项。原仓库的记录不变。`runs/rehearsal/` 必须不存在，若目录已存在则停止，保留原演练记录。

```sh
(
  set -eu
  root="$PWD"
  demo="$root/runs/rehearsal/clone"
  mkdir "$root/runs/rehearsal"
  mkdir "$demo"
  git archive HEAD -- . ':(exclude)study/frozen.json' ':(exclude)study/results.json' | tar -x -C "$demo"
  cd "$demo"
  test -f checks/rehearsal.py
  test ! -e study/frozen.json
  test ! -e study/results.json
  git init -q
  git add .
  git commit -qm 'test(study): 准备独立演练副本'
  uv sync --locked --python 3.12
  test -z "$(git status --porcelain)"
)
```

确认上一步成功后，在同一个根目录启动演练，再核对凭据。

```sh
root="$PWD"
(cd "$root/runs/rehearsal/clone" && uv run python checks/rehearsal.py --data "$root/data" --runs "$root/runs")
uv run python checks/check.py study
```

演练凭据在 `runs/rehearsal/evidence.json`，核对结果在 `runs/check/study.json`。缺凭据或校验失败时检查返回非零。副本需要另建运行环境。演练还会写入试验组构造的记录、逐人预测和评分凭据。没有独立的演练耗时记录。演练不改变[正式研究记录](../../study/README.md)。
