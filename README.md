# Percuss

Percuss 用十二导联心电图研究室性早搏起点。当前代码可以模拟心跳、训练四十八块分类器，并在未见过的心脏与躯干和 84 人试验组上检查结果。用于研究和教学，不能用于诊断。

## 从源码运行

需要 Python 3.12 或更新版本和 uv。从项目根目录执行下面的命令可以复现本轮 4500 人的检查。新版传导覆盖整个心室内膜，正常心跳从左侧三处、右侧两处出发。已有旧版案例库时仍要重新检查物理、生成波形和选档。

```sh
uv sync
uv run percuss fetch hearts torsos
uv run python study/check.py physics
uv run percuss build --patients 4500
uv run percuss train
uv run python study/check.py inference
```

物理检查需要本地试验组，目录为 `data/otva/pilot/*.csv` 和 `data/otva/pilot_labels.csv`。已有这两项时直接使用。只有显式运行 `uv run percuss fetch otva` 才会获取原始压缩包和诊断表，并按 `study/pilot_patients.json` 的固定名单提取试验记录。持有锁定组的研究工作区不应执行这条下载命令。

三个命令都支持 `--data` 和 `--runs`，默认目录是 `data/` 和 `runs/`。生成、训练和物理检查接受 `--jobs 1` 到 `--jobs 5`。完整计算需要较长时间。想先看小规模流程，可以先跑下面两条命令。它们使用独立目录 `runs/single-endocardium-v2-base/`，只用平均心脏和平均躯干，不能作为模拟考试成绩。

```sh
uv run percuss build --single --patients 24 --jobs 1
uv run percuss train --single --jobs 1
```

- `fetch` 按来源清单核对 MD5，下载先写到 `.part`，中断后重新运行原命令即可。
- 物理检查逐项打印阈值和实际值。正常心跳的 I、II、V5、V6 向上和 V1 向下各需至少 75% 的虚拟病人符合。只有早搏相关或宽度单独未通过时，才允许微调一次。起搏、早搏或物理一致性最终未通过时停止。仅正常心跳的方向、相关或宽度未通过时，继续倒推，主模型只看早搏。
- `build` 默认生成 3000 人。上面的命令指定 4500 人，共 18 万次早搏。每人单独留存断点，每 50 人合并到一个数值块。重复运行会跳过完整块，并复用同一版物理检查的 520 人。改变模型是否输入正常心跳，无需重算波形。
- `train` 用 CPU 和种子 0 分别训练 0、1、2 倍模拟器误差，按试验组留一左右对数损失选档，再对五个种子的预测取平均。每轮都保存训练状态，重新运行可恢复。分块和定位误差共用平均心脏的朝向与主动脉瓣原点。五折考试每折单独拟合分块和网络，同时留出四颗 CT 心脏与五个躯干。若主模型使用正常心跳，还会用相同误差档和种子另训五个只看早搏的对照模型。
- 检查结果写入 `runs/check/physics.json` 和 `runs/check/inference.json`。有任一未通过项时进程返回非零。试验组只用于对照、选档和校准，任何网络的梯度更新都只使用模拟波形。

检查表后列出十一部位的混淆计数和两项对照。“左右加人数”沿用模型校准后的左右概率，各侧内部按其余病人的部位人数加一分配。只看早搏的模型用于检查加入正常心跳后，左右 AUC、左右和部位对数损失是否改善。差值均为主模型减去对照，AUC 越高越好，损失越低越好。95% 区间由病人配对重抽 2000 次得到，两项比较都不参与通过判定。详见[第二阶段协议](study/protocol.md)。

当前物理检查使用 `runs/physics/endocardium-v2/`，起始参数的案例库使用 `runs/library-endocardium-v2-base/`，保留旧版 `runs/library/`。心脏网格和躯干分解可以跨版本复用。新版案例库内，主模型与校准数据在 `train-4500-paired/ensemble/`，对照在 `train-4500-paired/pvc-only/ensemble/`。若主模型改为只看早搏，选档、模型和考试会单独写入 `train-4500-pvc/`。

Python 接口 `percuss.infer.locate.locate` 接收模型目录、处理后的早搏和可选正常心跳，返回分块概率、左侧概率、八成范围及候选模拟波形。当前没有面向原始记录的网页报告或查看器。模型只在本地生成，仓库不包含病人记录和训练产物。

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
