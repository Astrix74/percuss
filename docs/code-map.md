# 文件与类速查

先读[架构导读](architecture.md)看调用顺序。这里按包查源码，点击类名可跳到定义。破折号表示文件没有顶层类。前端文件见[网页部分](architecture.md#网页源码)，研究检查和测试见[另一份速查](code-map-checks.md)。

本表由 `uv run python -m checks catalog` 从 Python 文件和类说明生成。

## 入口与文件

`src/percuss/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../src/percuss/__init__.py) | 用模拟心电图训练模型，研究室性早搏的起点。命令行和研究检查共用这些计算。 | — |
| [`cli.py`](../src/percuss/cli.py) | 提供单人报告、数据获取和可复现研究所需的命令行入口。 | — |
| [`run.py`](../src/percuss/run.py) | 把中间结果原子写入运行目录，记录每次计算的环境和耗时。 | — |
| [`sources.py`](../src/percuss/sources.py) | 核对公开数据并支持断点续传，所有读取器都先检查清单。 | — |

## 一、心脏、躯干和分块

`src/percuss/anatomy/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../src/percuss/anatomy/__init__.py) | 读取心脏和躯干网格，确定电极位置、临床部位和心室分块。物理计算使用网格，训练和评分共用部位编号。 | — |
| [`heart.py`](../src/percuss/anatomy/heart.py) | 从 KCL 四腔心网格建立心肌图，缓存一次有限元装配供不同姿势重复使用。 | [`Coordinates`](../src/percuss/anatomy/heart.py#L18)　保存心室高低、环向和内外坐标，供传导层与起搏定位使用。<br>[`Heart`](../src/percuss/anatomy/heart.py#L27)　保留一颗心脏的图、位置标签和把细网格电位转到粗节点的算子。<br>[`HeartFrame`](../src/percuss/anatomy/heart.py#L234)　分块时只读心室节点和五个标志点，无需载入传播图和有限元矩阵。 |
| [`sites.py`](../src/percuss/anatomy/sites.py) | 由心腔和瓣膜确定左右及临床部位，供起点抽样与分块使用。 | — |
| [`torso.py`](../src/percuss/anatomy/torso.py) | 读取躯干表面并把九个电极落在体表，供放置心脏与导联场计算。 | [`Torso`](../src/percuss/anatomy/torso.py#L16)　记录体表三角形和电极，编号零对应平均躯干。 |

## 二、从起点到电位

`src/percuss/physics/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../src/percuss/physics/__init__.py) | 计算心肌激动时间和躯干导联场，合成十二导联心电图。虚拟病人生成和物理检查共用这些计算。 | — |
| [`activation.py`](../src/percuss/physics/activation.py) | 把心肌和浦肯野层连成有向图，求早搏、正常和束支阻滞的到达时间。 | [`Tissue`](../src/percuss/physics/activation.py#L13)　给出模拟心肌激动用的典型速度、层间延迟和平台期回落比例。<br>[`Activation`](../src/percuss/physics/activation.py#L38)　一个虚拟病人的所有起点共用同一张有向传播图。 |
| [`ecg.py`](../src/percuss/physics/ecg.py) | 从九个电极的权重和心肌激动时间合成十二导联。 | — |
| [`leadfield.py`](../src/percuss/physics/leadfield.py) | 用常数三角形边界元求均匀躯干导联场，通过互易定理复用。 | [`BoundaryField`](../src/percuss/physics/leadfield.py#L46)　每个躯干只分解一次矩阵，换电极时只解九个右端项。<br>[`Grid`](../src/percuss/physics/leadfield.py#L92)　在心脏活动范围预计算七毫米网格，换姿势后用三次插值读取电位。 |
| [`volume.py`](../src/percuss/physics/volume.py) | 用独立的三维有限体积法核对边界元，不使用任何边界元系数。 | — |

## 三、统一两种来源的心跳

`src/percuss/signal/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../src/percuss/signal/__init__.py) | 从真人记录中挑出早搏和正常心跳。模拟和真人波形按同一规则对齐，供模型和波形检查使用。 | — |
| [`beats.py`](../src/percuss/signal/beats.py) | 从真人心电记录中分出早搏与正常心跳，供试验组和终考使用。 | [`Cluster`](../src/percuss/signal/beats.py#L27)　保存一类心跳的中位波形、间期和可信边界，供选择和逐例复核。<br>[`Windows`](../src/percuss/signal/beats.py#L146)　保存原来的双拍输入、未归一的逐次早搏与正常中位波形，标记早搏回退。<br>[`Segmentation`](../src/percuss/signal/beats.py#L215)　一次分拍得到的各组、连续波形和逐组峰位置。 |
| [`prepare.py`](../src/percuss/signal/prepare.py) | 对齐模拟与真人心跳，提取方向、宽度和波形检索所需的特征。 | [`Beat`](../src/percuss/signal/prepare.py#L15)　网络和波形检查都接收八导联、四十点的心跳。 |

## 四、构建虚拟病人和案例库

`src/percuss/simulate/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../src/percuss/simulate/__init__.py) | 抽取个体差别，把心脏、躯干和传导参数组装成虚拟病人。按编号生成心跳并保存为案例库，供物理检查、训练和考试使用。 | — |
| [`batch.py`](../src/percuss/simulate/batch.py) | 批量生成物理检查和训练共用的心跳，按躯干复用导联场。 | [`Case`](../src/percuss/simulate/batch.py#L30)　用编号独立确定解剖和随机种子，不依赖运行顺序。 |
| [`library.py`](../src/percuss/simulate/library.py) | 按编号生成虚拟病人，按块保存心跳和起点，供训练和考试读取。 | [`PhysicsFailed`](../src/percuss/simulate/library.py#L36)　物理硬性条件未通过时阻止建库和训练，验收命令据此列出未运行项。<br>[`Library`](../src/percuss/simulate/library.py#L136)　保留按人排列的模拟波形、起点和解剖，分组在展开到早搏之前完成。 |
| [`patient.py`](../src/percuss/simulate/patient.py) | 抽取姿势和传导差别，把心脏放入躯干，供多次模拟心跳共用。 | [`Patient`](../src/percuss/simulate/patient.py#L18)　保存一个人的传导和电极权重，供其所有模拟心跳共用。<br>[`Pose`](../src/percuss/simulate/patient.py#L34)　记录固定轴旋转角度、左右上下平移和目标皮肤距离。 |

## 五、开发组数据

`src/percuss/data/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../src/percuss/data/__init__.py) | 只按名单读取试验组的心电图和诊断标签。为物理检查、校准和考试提供真人记录。 | — |
| [`otva.py`](../src/percuss/data/otva.py) | 从已校验的公开文件中仅提取固定试验名单，正式检查不会自动运行下载。 | — |
| [`pilot.py`](../src/percuss/data/pilot.py) | 仅按试验名单逐个打开记录，为物理与倒推提供同一份真人输入。 | [`Pilot`](../src/percuss/data/pilot.py#L27)　保存有可信早搏的记录及未检出名单，缺少正常心跳时保留零输入。 |

## 六、训练、校准和单人推断

`src/percuss/infer/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../src/percuss/infer/__init__.py) | 用模拟心跳训练分块分类器，用试验组校准概率并给出候选部位。各考场复用这里的五折划分和单模型预测。 | — |
| [`bundle.py`](../src/percuss/infer/bundle.py) | 定位随包模型，验证冻结文件，供单人报告、外接比较与复算共用。 | — |
| [`calibrate.py`](../src/percuss/infer/calibrate.py) | 用试验组校准左右和部位概率，逐人留一比较预测损失。 | [`Calibration`](../src/percuss/infer/calibrate.py#L32)　仅保存左右回归系数、温度与十三个部位的相对权重。<br>[`PilotScores`](../src/percuss/infer/calibrate.py#L88)　保存留一评分及每人对应的预测和损失，供同批病人配对比较。 |
| [`ensemble.py`](../src/percuss/infer/ensemble.py) | 读取小网络各个种子的权重，按人平均联合概率并分别校准左右和部位。 | [`Origin`](../src/percuss/infer/ensemble.py#L18)　沿用随包网络的卷积层，将可选的幅度信息和卷积输出一起交给全连接层。<br>[`Ensemble`](../src/percuss/infer/ensemble.py#L97)　同一输入上的多个起点网络。先对种子取平均，再按两个温度校准。 |
| [`folds.py`](../src/percuss/infer/folds.py) | 按心脏和躯干划分训练与考试病人，供各考场复用输入和单折预测。 | [`Fold`](../src/percuss/infer/folds.py#L14)　保留原考试顺序和分块中心，六种训练都沿用同一组编号。 |
| [`locate.py`](../src/percuss/infer/locate.py) | 将已处理的早搏和可选正常心跳变成分块概率与候选波形，供后续报告调用。 | [`Match`](../src/percuss/infer/locate.py#L14)　保留一个候选分块中相关最高的合成心跳。<br>[`Answer`](../src/percuss/infer/locate.py#L23)　汇总概率地图、左右、八成部位集合和不确定时的原因。 |
| [`network.py`](../src/percuss/infer/network.py) | 用 CPU 训练三层一维卷积分类器，为每个心跳给出四十八块的概率。 | — |
| [`origin.py`](../src/percuss/infer/origin.py) | 校验并运行单人模型，从五个首选部位各找一拍模拟波形作示意。 | — |
| [`structure.py`](../src/percuss/infer/structure.py) | 推断与训练共用的卷积网络结构，不加载训练工具。 | — |
| [`training.py`](../src/percuss/infer/training.py) | 先在三档误差中选一档，再训练五个正式模型和五个独立的模拟考试模型。 | — |
| [`waves.py`](../src/percuss/infer/waves.py) | 把同一人的双拍短窗或逐拍长窗整理成网络输入。 | [`Waves`](../src/percuss/infer/waves.py#L11)　每人连续存放若干对心跳，起止下标由累计拍数确定。 |

## 七、计算指标

`src/percuss/metrics/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../src/percuss/metrics/__init__.py) | 把分块概率换算成左右和部位成绩，按病人配对重抽并计算区间。校准对照和各考场共用这些统计方法。 | — |
| [`bootstrap.py`](../src/percuss/metrics/bootstrap.py) | 按病人配对重抽，为同一批预测计算区间和加权统计量。 | [`Sample`](../src/percuss/metrics/bootstrap.py#L41)　把逐拍统计量先合到病人，再用同一组计数进行全部重抽。 |
| [`classification.py`](../src/percuss/metrics/classification.py) | 把分块概率汇成左右和临床部位概率，按病人统计命中、覆盖和损失。 | — |
| [`formulas.py`](../src/percuss/metrics/formulas.py) | 在已对齐的双拍上自动近似论文公式，适用范围见外部评测协议。 | — |
| [`pairs.py`](../src/percuss/metrics/pairs.py) | 比较同折留出的左右或部位，供 checks pairs 和 checks origin 在各自的汇总里计算 AUC 和区间。 | — |

## 八、改变模拟条件并追查错误

`src/percuss/audit/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../src/percuss/audit/__init__.py) | 改变虚拟病人的姿势、传导和电极等条件，比较不同训练方法的表现。用这些考试结果检验报警信号和调温方法，也为通用考场提供试题。 | — |
| [`alarm.py`](../src/percuss/audit/alarm.py) | 检验六种报警信号能否识别错误，并比较不同调温方法。 | — |
| [`controls.py`](../src/percuss/audit/controls.py) | 沿用每折的训练名单和分块，训练不同误差档、仅早搏和单一身体的对照模型。 | — |
| [`exam.py`](../src/percuss/audit/exam.py) | 逐折读取各世界的波形和真值，保存对照预测和最近邻结果。 | — |
| [`runner.py`](../src/percuss/audit/runner.py) | 先核对五折存档，再生成各世界的波形、训练对照并汇总成绩。 | — |
| [`scoring.py`](../src/percuss/audit/scoring.py) | 比较不同世界的定位成绩和波形偏差，按同一批病人计算配对差。 | — |
| [`signals.py`](../src/percuss/audit/signals.py) | 为报警和调温准备额外种子，在各折上计算六项报警信号。 | — |
| [`tables.py`](../src/percuss/audit/tables.py) | 把十八个世界与试验组的配对结果排成检查表。 | — |
| [`temperature.py`](../src/percuss/audit/temperature.py) | 按病人和错误来源同时留出，比较固定温度、只看把握与六个信号调温。 | [`Observations`](../src/percuss/audit/temperature.py#L29)　十一部位条件概率和报警信号按心跳对齐，保留原折以排除同一病人。 |
| [`worlds.py`](../src/percuss/audit/worlds.py) | 生成十八个考试世界，先重建零改动病例并逐位核对存档。 | — |

## 九、复算真人检验

`src/percuss/study/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../src/percuss/study/__init__.py) | 从公开原始记录读取真人心跳和标签，按事先定好的细则评分。 | — |
| [`records.py`](../src/percuss/study/records.py) | 在内存里读取公开压缩包和诊断表，核对编号和标签，不解压到磁盘。 | [`Problems`](../src/percuss/study/records.py#L38)　异常消息只含分类计数，不带编号或原始内容，逐条明细另存在属性里。<br>[`SourceError`](../src/percuss/study/records.py#L83)　公开文件缺失或内容不符，消息可以直接显示给使用者。<br>[`RecordError`](../src/percuss/study/records.py#L87)　可公开的记录错误类别，不带文件名或原始数值。 |
| [`scoring.py`](../src/percuss/study/scoring.py) | 按终考细则从固定预测打分。拟合组和考试组始终分开，区间固定所有预测。 | — |

## 十、用真人波形学习左右和部位

`src/percuss/learn/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../src/percuss/learn/__init__.py) | 用真人波形和消融部位学习，在训练折内选择设置并校准。 | — |
| [`data.py`](../src/percuss/learn/data.py) | 将两种长度的心跳按人排列，标签与波形分开传递。 | [`Labels`](../src/percuss/learn/data.py#L13)　左右分别记作零和一。部位按十一类的列号编码，未知为负一。<br>[`Dataset`](../src/percuss/learn/data.py#L25)　按相同行号保存两种输入、学习标签、检验组标记与使用中位早搏的人数。 |
| [`features.py`](../src/percuss/learn/features.py) | 为 checks value 和 checks origin 提取网络特征与公式分数，返回数组供线性对照使用。 | — |
| [`final.py`](../src/percuss/learn/final.py) | 用全部双拍记录拟合已选网络，保存推断所需的张量和数值参数。 | [`Trained`](../src/percuss/learn/final.py#L28)　保留拟合设置和种子，导出时与推断参数一起记录。 |
| [`linear.py`](../src/percuss/learn/linear.py) | 为 checks value 和 checks origin 拟合频率与带惩罚的线性对照，返回对数概率供各自汇总。 | [`Basis`](../src/percuss/learn/linear.py#L14)　把波形标准化后换到训练样本张成的空间，结果相同而未知数更少。 |
| [`network.py`](../src/percuss/learn/network.py) | 用两类心跳学习左右和同侧部位，每轮每人只贡献一次损失。 | [`Setting`](../src/percuss/learn/network.py#L15)　一次小网络训练的扰动倍数、轮数和单周期峰值学习率。 |
| [`records.py`](../src/percuss/learn/records.py) | 从两份公开原件生成同一批人的短窗、逐拍长窗和分层标签。 | — |
| [`validation.py`](../src/percuss/learn/validation.py) | 按人分内外折，训练折内选择网络设置、温度与判左右的分界线。 | [`Fold`](../src/percuss/learn/validation.py#L21)　外折用总表行号，内折只用训练表的局部行号。<br>[`Fit`](../src/percuss/learn/validation.py#L55)　保存按内折顺序的留出概率、外折概率和选定的训练设置。<br>[`Method`](../src/percuss/learn/validation.py#L63)　模型只能接收外折训练标签，输出十一列联合概率。<br>[`Neural`](../src/percuss/learn/validation.py#L102)　内折用同一个随机起点比较各设置，外折用多个独立种子平均。<br>[`Prediction`](../src/percuss/learn/validation.py#L181)　保留内外折联合概率、训练折学到的分界与设置。 |

## 十一、接入和比较模型

`src/percuss/bench/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../src/percuss/bench/__init__.py) | 在固定的五折和模拟世界里比较定位模型。内置和外接模型都通过同一个接口交付分块概率。 | [`Locator`](../src/percuss/bench/__init__.py#L8)　每折新建一次。输入前八路是早搏，后八路是同一人的正常心跳。 |
| [`baselines.py`](../src/percuss/bench/baselines.py) | 对照方法和外部模型一样只拿试卷，经同一文件接口交回答案。 | — |
| [`cli.py`](../src/percuss/bench/cli.py) | 区分历史训练命令和基于文件的出题、对照、独立评分。 | — |
| [`datasets.py`](../src/percuss/bench/datasets.py) | 主办方从随包示例、正式模拟留出折或公开原件生成任务。 | — |
| [`exam.py`](../src/percuss/bench/exam.py) | 按折组织训练和盲测。原始考试存档只读，新增概率逐个世界保存。 | [`Saved`](../src/percuss/bench/exam.py#L25)　复用原五折模型和报警实验的额外种子。 |
| [`exchange.py`](../src/percuss/bench/exchange.py) | 试卷和答卷文件的边界。评分不读取病例、模型、波形或运行缓存。 | [`FormatError`](../src/percuss/bench/exchange.py#L15)　文件可以被读取，但不符合答卷的结构约定。 |
| [`frozen.py`](../src/percuss/bench/frozen.py) | 保存可重放的模型。树只存数值，不反序列化 Python 对象。 | — |
| [`grading.py`](../src/percuss/bench/grading.py) | 外部答卷的统一计分。全零行仅在内部代表参测者主动弃答。 | — |
| [`models.py`](../src/percuss/bench/models.py) | 只用模拟训练病人的六十四近邻、残差网络、Transformer 和梯度提升树。 | [`Neighbors`](../src/percuss/bench/models.py#L18)　在本折全部训练早搏里逐批穷举，48 块合计补一个伪计数。<br>[`Residual`](../src/percuss/bench/models.py#L38)　保留原波形特征，每个块只学两层卷积带来的修正。<br>[`Transformer`](../src/percuss/bench/models.py#L75)　每个时间点对应一个向量，注意力同时看到全部四十个点。<br>[`Network`](../src/percuss/bench/models.py#L105)　选参和正式训练沿同一条八轮学习率曲线走，选中四轮就提前停。<br>[`Trees`](../src/percuss/bench/models.py#L154)　在加过一次模拟器误差的训练心跳上拟合主成分和多分类提升树。 |
| [`replay.py`](../src/percuss/bench/replay.py) | 用已经训练好的六种内置模型给新的心跳预测，供重算真人成绩使用。 | — |
| [`runner.py`](../src/percuss/bench/runner.py) | 选择模型，逐折续跑，最后合并已经完成的成绩单。 | — |
| [`scoring.py`](../src/percuss/bench/scoring.py) | 沿用各世界的病人顺序和重抽权重计分，先求配对差再取区间。 | — |
| [`tasks.py`](../src/percuss/bench/tasks.py) | 外部文件版协议的类别顺序、输入格式和训练声明。 | — |

## 十二、单人报告

`src/percuss/viewer/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../src/percuss/viewer/__init__.py) | 从本地记录生成单人报告，训练与校准由推断层负责。 | — |
| [`output.py`](../src/percuss/viewer/output.py) | 用同一份结构化结果生成终端结论和离线网页。 | — |
| [`prediction.py`](../src/percuss/viewer/prediction.py) | 核对真人训练模型及 V2 对照的文件，组合单人报告所需的数据。 | [`MissingBeat`](../src/percuss/viewer/prediction.py#L16)　缺少早搏或正常心跳时，停止定位并保留各组摘要。 |
| [`record.py`](../src/percuss/viewer/record.py) | 逐行校验用户的十二导联 CSV，保留研究读取函数原有的缺值处理方式。 | [`Recording`](../src/percuss/viewer/record.py#L17)　保存标准导联顺序的波形、整数采样率和文件内的模拟标记。 |

## 十三、大语言模型离线试题

`src/percuss/quiz/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../src/percuss/quiz/__init__.py) | 离线小考场的公共错误类型。 | [`QuizError`](../src/percuss/quiz/__init__.py#L4)　只包含可公开的错误说明，不带逐题内容。 |
| [`cli.py`](../src/percuss/quiz/cli.py) | 提供离线出题和评分命令，调用大语言模型由使用者负责。 | — |
| [`make.py`](../src/percuss/quiz/make.py) | 把模拟或真人心跳写成独立题目，对照概率与标签只进入本地评分文件。 | — |
| [`score.py`](../src/percuss/quiz/score.py) | 从模型原话中读取独立回答，按人配对比较左右和部位，只返回汇总。 | [`Reply`](../src/percuss/quiz/score.py#L22)　左右和部位可以只回答一项，主动放弃单独计数。 |
