# Percuss

Percuss 用十二导联心电图研究室性早搏起点。当前代码可以模拟心跳、训练四十八块分类器，并在未见过的心脏与躯干和 84 人试验组上检查结果。用于研究和教学，不能用于诊断。

在 250 位从未用过的真人身上，能评分的 234 人里它分对左右 215 人，左侧 52 人只认出 35 人，没有胜过简单方法。具体部位只比“知道左右再报常见部位”好一点。全部数字和局限见[终考结果](study/results.md)。

## 从源码运行

需要 Python 3.12 或更新版本和 uv。从项目根目录先运行物理检查，再按结果决定是否进入第二阶段。模拟采用 CT 朝向和与真人一致的方向窗，整层心室内膜的等效快速传导速度取 1.0–2.0 m/s，典型值为 1.5 m/s。物理版本不同的案例库和模型不能混用。

```sh
uv sync
uv run percuss fetch hearts torsos
uv run python study/check.py physics
```

只有 `runs/check/physics.json` 中的 `eligible` 为 `true` 才能运行下面的建库和训练。

检查表中任何一项未通过，`passed` 都为 `false`，命令返回非零。是否继续另看 `eligible`，是否输入正常心跳看 `use_sinus`。当 `eligible` 为 `false` 时，倒推检查只列出五项未运行的标准，不读取旧模型。

```sh
uv run percuss build --patients 4500
uv run percuss train
uv run python study/check.py inference
```

物理检查需要本地试验组，目录为 `data/otva/pilot/*.csv` 和 `data/otva/pilot_labels.csv`。已有这两项时直接使用。只有显式运行 `uv run percuss fetch otva` 才会获取原始压缩包和诊断表，并按 `study/pilot_patients.json` 的固定名单提取试验记录。持有锁定组的研究工作区不应执行这条下载命令。

三个命令都支持 `--data` 和 `--runs`，默认目录是 `data/` 和 `runs/`。生成、训练和物理检查接受 `--jobs 1` 到 `--jobs 5`。完整计算需要较长时间。物理允许继续时，可以先用下面两条命令验证小规模流程。它们使用独立目录 `runs/single-layerspeed-v4/`，只用平均心脏和平均躯干，不能作为模拟考试成绩。

```sh
uv run percuss build --single --patients 24 --jobs 1
uv run percuss train --single --jobs 1
```

- `fetch` 按来源清单核对 MD5，下载先写到 `.part`，中断后重新运行原命令即可。
- 物理检查逐项打印阈值和实际值。正常心跳的 I、II、V5、V6 向上和 V1 向下各需至少 75% 的虚拟病人符合。起搏、心尖和左束支阻滞的净面积方向按能量中心对齐后的 120 ms 窗判定，旧窗结果并列显示。起搏、束支阻滞、物理一致性、分拍或左右早搏相关未通过时停止。若早搏只在宽度上超出 12 ms 的差值上限，照实记为未通过并继续。正常心跳任一项未通过时，继续倒推的主模型只看早搏。这两种情况可以同时发生。
- `build` 默认生成 3000 人。上面的命令指定 4500 人，共 18 万次早搏。每人单独留存断点，每 50 人合并到一个数值块。重复运行会跳过完整块，并复用同一版物理检查的 520 人。改变模型是否输入正常心跳，无需重算波形。
- `train` 用 CPU 和种子 0 分别训练 0、1、2 倍模拟器误差，按试验组留一左右对数损失选档，再对五个种子的预测取平均。每轮都保存训练状态，重新运行可恢复。分块和定位误差共用平均心脏的朝向与主动脉瓣原点。五折考试每折单独拟合分块和网络，同时留出四颗 CT 心脏与五个躯干。若主模型使用正常心跳，还会用相同误差档和种子另训五个只看早搏的对照模型。
- 检查结果写入 `runs/check/physics.json` 和 `runs/check/inference.json`。有任一未通过项时进程返回非零。试验组只用于对照、选档和校准，任何网络的梯度更新都只使用模拟波形。

检查表后列出十一部位的混淆计数和以下对照。它们不改变通过判定。试验组已用于多个版本的选择与评分，不能当作独立验证。详见[研究协议](study/protocol.md)。

- **两版互考。** 本地有 `endocardium-v2` 的 4500 人正式模型和对应病例时，检查会自动交叉使用两套五折权重和两版考试波形。每版模型重考自己的题时，必须逐值复现保存的概率。互考可以估计试题难度变化对成绩的影响。两版之间同时改变了朝向和速度，无法用这张表分辨二者各自的贡献。
- **只看 V2。** 由早搏 V2 的 R 波占比逐人留一拟合逻辑回归。与主模型并列报告原始 AUC、留一左右对数损失、答对人数和有八成以上把握时的表现。按病人配对重抽 4000 次。
- **左右加人数与只看早搏。** 前者在每一侧按其余病人的部位人数加一分配概率，后者检验加入正常心跳是否改善预测。分别按病人配对重抽 2000 次。

差值均为主模型减去对照，AUC 越高越好，损失越低越好。物理检查使用 `runs/physics/layerspeed-v4/`，案例库使用 `runs/library-layerspeed-v4/`。心脏网格和躯干分解可以跨版本复用。案例库内，主模型与校准数据在 `train-4500-paired/ensemble/`，只看早搏的对照在 `train-4500-paired/pvc-only/ensemble/`。若主模型改为只看早搏，选档、模型和考试会单独写入 `train-4500-pvc/`。

Python 接口 `percuss.infer.locate.locate` 接收模型目录、处理后的早搏和可选正常心跳，返回分块概率、左侧概率、八成范围及候选模拟波形。当前没有面向原始记录的网页报告或查看器。模型只在本地生成，仓库不包含病人记录和训练产物。

## 第三阶段第一批

物理 21 项检查均通过。倒推 5 项通过 4 项，模拟定位误差中位数为 12.2982 mm，未达到 12 mm 的要求。第三阶段固定这个模型，检验它在哪些条件下会有把握地答错。运行前需要上面的 4500 人案例库、2 倍误差的五折模型及原始心脏网格。

```sh
uv run python study/check.py audit
```

程序从头生成原来的 500 位考试病人，核对五折存档中的全部概率。任何一位不一致都会停止。通过后，在同一批人上分别改变电极、姿势、传导或部位命名，连同零改动和混合改动共 18 个世界。六种训练都用单折模型，不作真人校准。试验组只作描述，不参与选择。区间按人配对重抽 2000 次。

完整计算耗时较长。默认最多使用五个计算进程，可用 `--jobs` 降低并行数。中断后重跑同一命令，按人续算波形、按轮续训。波形、权重和重抽结果分别存于 `runs/audit/layerspeed-v4/` 下的各世界和对照训练目录。逐项结果见 `runs/check/audit-tables.md`，完整配对差、导联净面积和部位概率见 `runs/check/audit.json`。本检查没有成绩门槛，不涉及报警、调温或三维体积法世界。

## 报警和调温

第一批完成后运行 `uv run python study/check.py alarm`。默认五个计算进程，`--jobs` 可调低。先复核零改动，再为每折训练四个额外种子。额外种子只计算分歧。主模型不变，分别留出考试病人和同一来源的改动。试验组只作描述。

每轮训练可续跑，六个信号按折和世界保存。逐项检查表在 `runs/check/alarm-tables.md`，完整结果在 `runs/check/alarm.json`，调温系数在 `runs/audit/layerspeed-v4/alarm/coefficients.json`。所有差值都用同一批病人配对重抽 2000 次。

## 通用考场

先完成第三阶段第一批。默认考六种模型，另需报警实验留存的每折四个种子。可单独指定 `cnn`、`ensemble`、`resnet`、`transformer`、`trees` 或 `neighbors`。任何一次考试都先核对原模型 cnn 与第一批存档，概率逐位相同才继续。见[事前约定](study/bench.md)。

```sh
uv run percuss bench --jobs 4
uv run percuss bench --model neighbors
```

接入自己的模型时，把下面的例子保存为当前目录的 `my_locator.py`。它只按训练集的分块频率猜，每块加一，适合检查接口。

```python
import numpy as np


class Prior:
    name = "prior"

    def fit(self, x, patch, fold):
        counts = np.bincount(patch, minlength=48) + 1
        self.prob = counts / counts.sum()

    def predict(self, x):
        return np.tile(self.prob, (len(x), 1))
```

```sh
PYTHONPATH="$PWD" uv run percuss bench --model my_locator:Prior
```

考场按 `模块:类名` 导入无参类，每折新建一个实例。`fit` 收到本折模拟训练波形 `[n, 16, 40]`、分块编号 `[n]`（0 至 47）和折号（0 至 4）。前八路是早搏，后八路是同一人的正常心跳，缺失时填零。要按本批规则训练，可在每批调用 `percuss.infer.network.augment(batch, 2, True)`，种子用 `100 + fold`。

`predict` 只收到同样形状的波形。按输入顺序返回 `[n, 48]` 的有限非负概率，每行和为 1。模型不能根据调用顺序猜世界。四个命名世界和零改动共用预测。分块编号的含义随折变化，不要跨折混用。

`--data` 和 `--runs` 可指定已有目录。`--jobs` 默认 1，最多 4。每折每个世界的概率保存在 `runs/bench/<name>/fold-<折号>/`，成绩单在 `runs/bench/<name>/card.json`，总表在 `runs/check/bench-tables.md`。中断后重跑原命令，未完成的折可能需要重新训练，已有预测会复用。请保持输入与模型不变，更换外接实现或参数时给 `name` 换个独立的名字。

正式终考主评分完成后，负责人可以从仓库根目录单独运行一次 `uv run percuss bench --exam`。这一步只用 [模型清单](study/bench-models.json) 里的六种模型。程序先核对主评分完成记录和模型文件，独占写入开始标记后才校验并读取心跳与标签。**写标记后不能重开**。逐人概率只读保存在锁定目录的 `bench/`，仓库内的 `study/bench-results.json` 只含汇总。等宽对照的常见部位次序固定来自试验组，判断规则见[追加约定](study/bench.md#看过结果以后加的)。

## 真人终考

先按[评分细则](study/protocol.md)用试验组演练。在 `runs/rehearsal/clone` 准备一份已提交、干净的本地副本，保留原工作区的模型和试验数据。以下从原工作区根目录运行，演练目录除副本外应为空。

```sh
root="$PWD"
(cd runs/rehearsal/clone && uv run python study/rehearsal.py --data "$root/data" --runs "$root/runs")
uv run python study/check.py study
```

演练自动生成假压缩包和假诊断表，模拟缺正常心跳、缺数值和部位未知。脚本只在演练副本里提交三次针对假资料的处理，在读完第一份心电图后强制结束一次子进程，验证中断恢复、重新冻结、重取和沿用心跳、拒绝文件改动和评分后重开。独立复算只读 `runs/rehearsal/inputs/`，成绩和校准参数在 `runs/rehearsal/results/`。检查命令只核对演练记录。

正式终考由负责人取得同意后执行。先在干净的源码仓库根目录运行 `uv run percuss study --freeze`。冻结记录写到 `study/frozen.json`。正式文件由负责人放在仓库外的 `~/.local/share/percuss-locked/`，原始文件只读、目录可写。

1. `uv run percuss study --extract` 只校验并读取 `PVCVTRawECGData.zip`，核对去掉试验组后有 250 人，提取心跳。
2. `uv run percuss study --score` 才校验并读取 `Diagnosis.xlsx`，先核对侧别和部位，再写下评分标记。此后即使程序中断也不能重开。逐人文件和校验值留在锁定目录下的 `study/`，仓库内的 `study/results.json` 只含汇总结果。

各命令的 `--data`、`--runs` 分别指定试验数据和训练产物，不改变正式锁定目录。核对失败时屏幕只显示类别和数量。编号和明细留在锁定组 `study/` 下当次尝试的 `failed.json`，同目录的 `frozen.json` 保存当时的冻结原件。

评分标记写入前，按协议检查所有问题，公开说明原因、改动和重试次数。说明里不要写病人信息。

- 修了程序，先提交改动，保留未跟踪的 `study/frozen.json`。运行 `uv run percuss study --refreeze --retry-note "改动说明"`。程序核对首次冻结的模型、校准文件和拟合组资料，归档旧记录，在新记录中写入旧记录的 SHA-256 和原因。
- 取心跳或核对诊断表时进程中断，保留现场，在原命令后加 `--retry-note "中断原因和处理"`。下一次命令取得独占锁后，会为未结束的尝试补记中断和时间。已封存的心跳会自动补齐凭据，无需重读压缩包。重新冻结中断也按原命令重试，同一版本只归档一次。
- 在失败的 `--extract` 或 `--score` 命令后加 `--retry-note "改动说明"` 重试。重新冻结默认沿用已取的心跳，修正诊断表读取程序后直接重试评分即可。
- 只有修改了取心跳的程序且已经成功取过心跳，才用 `uv run percuss study --reextract --retry-note "重取原因"`。旧心跳和提取凭据移到原尝试目录，新的 `extracted.json` 记录心跳变化人数。评分标记写入后，重新冻结、重取和重评都会被拒绝。

## 验证

```sh
uv run ruff check . && uv run ruff format --check .
uv run pyright
uv run pytest
uv run pytest -m realdata
```

默认测试用合成数据，不需要联网。带 `realdata` 标记的测试需要本地心脏、躯干和试验组。物理推导及核查图位置见[物理模型说明](docs/physics.md)，研究边界及后续阶段见[设计稿](docs/design.md)。

## 与已有研究的关系

[Pilia 等](https://arxiv.org/abs/2209.08095)用大量模拟心电回归起点坐标。Percuss 将心室划成四十八块，关注概率能否在新病人身上保持可信。[Doste 等](https://www.frontiersin.org/articles/10.3389/fphys.2022.909372/full)用同一公开人群研究左右判断，是本项目的外部参照。试验组与整个人群的成绩不能直接比较。

[神户大学的双节律研究](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11448329/)提出正常心跳可以帮助抵消心脏转位，本项目在模拟里保留每位病人自己的正常心跳。[Grandits 等](https://arxiv.org/abs/2411.00165)讨论了由相同心电图反推不同激动过程的问题，本项目不要求输入病人的心脏影像。[Buttmann 和 Lehrmann](https://zenodo.org/records/24584696)研究全身体表电位和躯干误差，这里限定为十二导联，并使用试验组对照。[EASY-PVC](https://esc365.escardio.org/journal/88440) 等临床规则另有临床验证，Percuss 的模拟成绩不代表临床性能。

## 来源和许可

代码采用 [MIT 许可证](LICENSE)。伦敦国王学院的 [20 颗 CT 心脏](https://zenodo.org/records/4590294)与[四腔心形状模型](https://zenodo.org/records/4593739)、Bender 等的[躯干与电极](https://zenodo.org/records/20086105)按 CC BY 4.0 提供。本地计算会筛选心室、简化传播图、对齐姿势并将电极投影至体表。

[早搏心电图数据](https://doi.org/10.6084/m9.figshare.c.4668086.v2)的元数据标为 CC0，文件自身未填写许可。[数据论文](https://doi.org/10.1038/s41597-020-0440-8)采用 CC BY 4.0。下载来源、文件编号和校验值在 [sources.toml](src/percuss/data/sources.toml)。
