# 从一次早搏读懂 Percuss

可以先读正向模拟和反向推断，再看评测入口，再按问题查[文件与类速查](code-map.md)。前者讲数据为什么这样流动，后者列出每一个 Python 文件和顶层类，点名字可看定义。

## 第一遍，从已知起点生成训练数据

```mermaid
flowchart LR
    A[心脏网格和躯干] --> B[虚拟病人]
    B --> C[指定起点]
    C --> D[计算心肌各处激动时间]
    B --> E[计算电极对各处的权重]
    D --> F[合成十二导联]
    E --> F
    F --> G[对齐并缩成八路四十点]
    G --> H[案例库]
    C --> I[按起点标记分块]
    I --> H
    H --> J[训练分块分类器]
```

| 跟踪什么 | 对象与代码 | 为什么要这一步 |
|---|---|---|
| 一个人 | [Case](../src/percuss/simulate/batch.py) 记录编号和解剖组合。[Pose 和 Patient](../src/percuss/simulate/patient.py) 保存姿势、心脏及电极权重 | 换起点时复用同一套身体，控制个体因素 |
| 一拍 | [Activation.pace](../src/percuss/physics/activation.py) 从一个起点计算信号到达时间。[ecg](../src/percuss/physics/ecg.py) 合成十二导联 | 前者回答什么时候到，后者回答电极能记录到什么 |
| 一对输入 | [Beat 和 paired_inputs](../src/percuss/signal/prepare.py) 把早搏和同一人的正常拍组成 16 × 40 矩阵 | 每拍保留八条独立导联。其余四条可由 I、II 算出 |
| 一批人 | [Library](../src/percuss/simulate/library.py) 每人 40 次早搏和一次正常拍。[Fold](../src/percuss/infer/folds.py) 先按解剖划人 | 若先打散心跳，训练集和测试集可能见到同一个人 |
| 一次训练 | [training](../src/percuss/infer/training.py) 组织选档、训练和核对。[structure](../src/percuss/infer/structure.py) 定义一维卷积，[network](../src/percuss/infer/network.py) 负责扰动和优化 | 只有模拟的起点能直接监督 48 类。训练损失用已知分块计算，反向传播只更新网络权重 |

## 第二遍，从真人心电图倒推部位

从 [locate 命令](../src/percuss/cli.py) 开始，在 [report](../src/percuss/viewer/prediction.py) 看输入变成结果。单人模式不运行建库或训练。

1. [Recording](../src/percuss/viewer/record.py) 保存采样率和十二导联。[Segmentation](../src/percuss/signal/beats.py) 保存一次分拍得到的心跳组和峰位置。缺少可信早搏或正常心跳就停止。
2. [Waves](../src/percuss/infer/waves.py) 整理两种输入。逐拍网络看每次早搏的长窗和相对幅度，迁移网络看两类心跳的短窗中位波形。
3. [Ensemble](../src/percuss/infer/ensemble.py) 按人平均各拍和五组权重的联合概率，分别调温。[origin](../src/percuss/infer/origin.py) 核对文件，平均两种网络的结果，从首选五个部位分别找出最相似的模拟早搏作示意。
4. [report](../src/percuss/viewer/prediction.py) 由 11 类概率算出左右和累计至少八成的最短名单。模型假定起点在这 11 类中。两侧概率都低于八成时保留名单，不下左右结论。
5. [output](../src/percuss/viewer/output.py) 从同一个结果对象生成终端文字与网页。人工选拍时不引用自动选拍的交叉验证统计。

## 第三遍，分清不同的评测入口

| 入口 | 参与对象 | 要回答的问题 |
|---|---|---|
| [audit](../src/percuss/audit/runner.py) | 固定起点和病人，修改电极、姿势或传导 | 模拟条件改变，错误会怎样变化？ |
| [文件评测](guides/benchmark.md) | 独立进程、固定公式或现有模型 | 只看波形，能判断左右、部位或模拟分块吗？ |
| [五折训练](../src/percuss/bench/runner.py) | 六个内置模型和实现 [Locator](../src/percuss/bench/__init__.py) 的外部模型 | 输入与评分相同时，谁的 48 类预测更可靠？ |
| [results](../checks/clinical/results.py) 与 [literature](../checks/clinical/literature.py) | 上一次真人检验和后来加入的文献对照 | 历史结果能否重算？同一批人的左右成绩有何差异？ |
| [quiz](../src/percuss/quiz/cli.py) | 按题返回左右和命名部位的文本模型 | 模型能否按要求交回答案，表现如何？ |

### 从一张试卷读懂 Bench

1. [任务定义](../src/percuss/bench/tasks.py)规定类别顺序和训练声明。[出卷](../src/percuss/bench/datasets.py)决定哪些人入题，建立真值、病人分组与本折坐标。
2. [文件接口](../src/percuss/bench/exchange.py)拆开波形和答案。随机题号用来对齐，试卷摘要用来防串卷。只把输入文件交给模型。
3. [内置对照](../src/percuss/bench/baselines.py)和[独立示例](../examples/bench_predict.py)都只交答卷。左右公式不必虚构分块概率。需要先从分块汇总成左右或部位概率时，由模型端负责。
4. 评分方按题号还原顺序，核验字段和训练声明。[计分](../src/percuss/bench/grading.py)只处理对齐后的数组，用病人分组做配对比较，不执行参测模型代码。先看[评分规则](specs/benchmark.md)，再看[手算测试](../tests/test_benchmark.py)。
5. [命令行](../src/percuss/bench/cli.py)只做分发。没有子命令时保留旧版训练、选模与续跑。旧版按原始研究规则重放，和文件评测各自保留分数。

专题检查留在 `checks`，已安装的命令不依赖这个开发目录。

## 包的分工

先读 `src/percuss/cli.py` 找到命令入口，再沿下面的流程追踪输入和输出。不了解心电图时先看[第一阶段报告](research/first-stage.md)。以下包内路径都相对 `src/percuss/`。

### 依赖方向

下表按依赖顺序列出。底层不能反过来调用上层。bench、quiz 和 viewer 是并列的使用入口，不能互相导入。`tests/test_layers.py` 中的 `test_layer_dependencies` 检查包内的静态导入。

| 文件或包 | 负责的数据和操作 |
|---|---|
| `run.py`、`sources.py` | 写文件、记环境和耗时，按来源清单取数据并校验。 |
| `anatomy/` | 读取心脏、躯干和电极，定义部位和分块。 |
| `physics/` | 计算激动时间、导联场和十二导联心电图。 |
| `signal/` | 从记录中选心跳，把真人与模拟波形变成相同格式。 |
| `simulate/` | 组装虚拟病人，批量生成病例和案例库。 |
| `data/` | 提取试验组，按病人配对波形和标签。 |
| `metrics/` | 按部位或左右打分，按病人重抽并估计区间。 |
| `infer/` | 划分五折、训练网络、预测、校准和生成单人答案。 |
| `audit/` | 改变模拟条件，比较训练方法，检查报警与调温。 |
| `study/` | 从公开原始记录读取真人心跳和标签，按事先定好的细则评分。 |
| `learn/` | 按人组织双拍和逐拍输入，在训练折内学习左右和同侧部位、选择设置与调温。 |
| `bench/` | 通过统一接口比较不同模型。 |
| `viewer/` | 校验用户记录和随包模型，生成单人报告。 |
| `quiz/` | 把两种心跳写成文字，按题号读取大语言模型的回复，复用真人检验的指标比较对照。 |
| `cli.py` | 解析命令行参数，调用对应流程。 |

依赖顺序和数据处理顺序有区别。例如 `infer/` 在选择训练参数时就要用 `metrics/` 计算损失。指标模块只需要概率和标签，不依赖具体模型。

## 生成并训练

建议先读 `simulate/batch.py` 里一个人的计算，再读批量建库和训练。

1. `anatomy/heart.py` 和 `anatomy/torso.py` 读取网格。前者还给出心脏对齐矩阵。`anatomy/sites.py` 为起点分配部位，训练时再按本折心脏确定分块。
2. `simulate/patient.py` 抽取姿势和传导参数。`physics/leadfield.py` 计算心脏各处对九个电极的影响。一个 `Patient` 保存心脏、传导参数、权重矩阵和实际抽到的个体参数。
3. `simulate/batch.py` 选定起点。`physics/activation.py` 计算每个节点的激动时间，`physics/ecg.py` 用同一个病人的权重合成波形。`signal/prepare.py` 统一处理每次早搏和正常心跳。
4. `simulate/library.py` 生成 `Library`。每人有 40 次早搏、一次正常心跳、起点坐标和部位。`infer/folds.py` 先按病人划分训练与考试，再将每次早搏和同一个人的正常心跳配对。
5. `infer/training.py` 把起点转成分块编号，交给 `infer/network.py`。每批输入是 `[样本数, 16, 40]`，输出是 `[样本数, 48]` 的分块分数，换算成每行总和为 1 的概率。
6. `data/otva.py` 提取试验组。`data/pilot.py` 生成 `Pilot`，包含检出早搏者的波形、左右、部位及未检出名单。`infer/calibrate.py` 用真人标签和网络输出做比较与校准。`infer/training.py` 保存模型权重、校准参数和各块代表波形。

[模拟规格](specs/simulate.md)列出个体差别和单位，[推断规格](specs/infer.md)区分五折考试用的模型与单人预测用的模型。

## 对一张心电图给出答案

`percuss locate` 调用 `viewer/record.py` 校验 CSV，再由 `percuss.viewer.prediction.report` 选拍、核对随包模型，调用 `percuss.infer.origin.probabilities` 并生成 [JSON](specs/viewer.md)。`percuss.viewer.output.html` 转义同一份 JSON 后写入模板，生成不依赖其他文件的网页。

## 网页源码

后端只组装数据。[单人页](../viewer/index.html) 和 [互动页](../viewer/explore.html) 分别应用 [基础样式](../viewer/style.css) 和 [互动样式](../viewer/explore.css)。[部位比较布局](../viewer/pairs.html) 和 [样式](../viewer/pairs.css) 在构建时嵌入两页。

| 源文件 | 修改哪类行为时看 |
|---|---|
| [main.ts](../viewer/main.ts) | 分拍结果、拒绝判断、条件概率与候选名单 |
| [explore.ts](../viewer/explore.ts) | 在五种条件下切换起点和对照 |
| [heart.ts](../viewer/heart.ts) | 心室视角、起点选择、激动等时线 |
| [ecg.ts](../viewer/ecg.ts) | 重建肢体导联、十二条曲线及时间刻度 |
| [pairs.ts](../viewer/pairs.ts) | 部位两两比较，区分真人和模拟 |
| [shared.ts](../viewer/shared.ts) | 播放、百分数、中文名称和参考心脏 |
| [build.mjs](../viewer/build.mjs) | 生成离线模板并核对字节。运行包内的网页不直接手改 |

仓库根目录的 `viewer/` 保存前端源码。`main.ts` 负责报告，`explore.ts` 负责[互动页面](specs/explore.md)。两页共用 `heart.ts` 的心脏、`ecg.ts` 的波形、`shared.ts` 的播放器和部位名称，以及 `style.css` 的样式。

`checks/pages/reference.py` 计算平均心脏网格、激动时间和报告演示波形，写入 `viewer/reference.json`。`checks/pages/explore.py` 复用表面节点和波形截取函数，用错误分析模块的条件和 v4 模型计算 192 个起点的结果，写入 `viewer/explore.bin`。浏览器只读取数据、组合肢体导联和比较波形，无需运行物理或模型。

`checks/clinical/pairs.py` 生成[逐对部位比较](specs/pairs.md)，只保留各部位人数、排序正确率、区间和分组汇总。互动页使用 v4 的 `pairs.json`，单人报告使用随包流程五次交叉验证得到的 `origin-pairs.json`。两页由 `viewer/pairs.ts` 读取各自的内嵌数据。

`viewer/build.mjs` 用 Vite 打包 TypeScript 和 three.js，内嵌样式、脚本、参考数据和内容安全策略，生成 `src/percuss/viewer/report.html` 与 `src/percuss/viewer/explore.html`。两者随 wheel 安装，运行时不需要 Node。`percuss explore` 直接复制完整页面。修改前端后须[重建并核对两份文件](../CONTRIBUTING.md)。

```mermaid
flowchart TD
    A[十二导联记录] --> B[分拍并选出两类心跳]
    B -->|缺少可信早搏或正常心跳| C[停止定位]
    B -->|两类齐全| D[整理短窗和逐拍长窗]
    D --> E[预测 11 类联合概率]
    F[本地模型权重] --> E
    E --> G[调温并平均两个网络的概率]
    G --> H[单人答案]
    G --> I[为首选五个部位找模拟示例]
    I --> H
```

单人报告的推断路径只读随包参数，详见[推断规格](specs/infer.md)。`infer/locate.py` 中预测 48 块的 v4 模型供互动页、考试和历史复算使用。通用考场的真人题与 origin-v5 训练人群重合，不接入该模型。

## 用真人训练起点网络

按[实验方案](research/origin-network-plan.md)，`learn/records.py` 与历史复算共用原件读取和导联排序，`checks/origin/run.py` 复算随包成绩。`signal/beats.py` 保留每组的峰位置，复用旧选拍规则。长窗从各拍能量中心前 100 ms 取到后 400 ms，每 4 ms 平均一次，共 125 点。仅当整组都没有完整窗口时才用组中位波形，缺失尾部延用端点。

`infer/waves.py` 把连续多拍映射回同一个人。`learn/network.py` 每轮每人抽一拍，预测时先乘出十一部位概率，再按人平均。扰动沿用随包网络的导联混合与钟形波，零倍保留原波形。幅度取均方根，两个对数幅度特征按训练者等权标准化后接在卷积特征后。每轮把训练者平均分成每批约 64 人。

`learn/validation.py` 只按行号分折。试验组在内外折都参与训练。内折一组设置用每折一个种子，按调温后的联合损失选定设置，补齐五个种子，用内折平均概率重新确定左右和同侧部位的温度。外折用五个种子重训后按相同温度调温。各方法的左右分界都在内折最大化两侧平均准确率。`checks/origin/models.py` 登记对照和候选，回归的三个分支各自在相同内折上选惩罚。

`checks/origin/transfer.py` 登记两种迁移方法。第一种从随包网络的卷积层和 192 维隐层继续训练，选设置时用第一组权重，之后用全部五组。第二种固定 ECGFounder，用每人最多五段居中的原始记录或每秒重复的中位早搏生成特征，前者取各段特征的均值。两个输入形式在内折按十一部位损失选择。随机对照也在两种形式间选择，比较时先平均五组初值的概率。

把[指定版本的十二导联权重](https://huggingface.co/PKUDigitalHealth/ECGFounder/tree/d9b1793951b2342f5f7e84f1ac03cd37f8a08724)放入 `runs/models/ecgfounder/12_lead_ECGFounder.pth`。`checks/origin/founder.py` 首次核对字节数和 SHA-256，限制反序列化类型，逐层核对后只另存参数。后续只读取校验过的 safetensors。

`checks/origin/selection.py` 只用训练折里检验组的内折留出概率和标签挑选方法。每个外折的缓存用 `validation_rows` 和 `validation` 保存内折行号和十一部位联合概率。选定方法后再读取外折概率，分别保存候选 6（`candidate6`）和整套流程（`procedure`）的预测。

随包流程（`package`）把候选 2 换成仅保留幅度比的 `relative`，沿用同一个挑选函数。另三个变体只做输入分析。`median` 先取各次长窗早搏的中位波形再做幅度归一，`compact` 从毫秒波形重取前 90 至后 110 ms 的逐拍短窗，每 5 ms 一点，`no_amplitude` 去掉两项幅度。报告人数按 0.5 判左右，部位名单取累计概率首次达到八成的最短前缀。

运行 `uv run python -m checks origin --archive <压缩包> --diagnosis <诊断表> --jobs 7`。以一种方法的一个外折为单位分派任务，最多七个进程，每个进程一个线程。中间数组和逐人预测只保存在 `runs/origin/`。命中数取五次平均，损失先按人平均再配对重抽。左右 AUC 和单人报告的部位 AUC 共用 `metrics/pairs.py` 的同折比较。每次只比较同一分法、同一个外折模型给出的预测，合并各折的得分与可比人对数后相除，并列得半分。部位列依次对应 `anatomy/sites.py` 的 `DETAILED`。结果只用于本院人群的交叉验证。

沿用相同的原件参数，`origin-shuffle` 可单独重算第一种分法的三次标签打乱，排列种子为外折种子依次加 0、100000、200000，训练种子不变。完整的 `origin` 也会运行这项检查。主分析按人重抽 2000 次。事后比较另列，使用种子 11 重抽 10000 次。

- `procedure_minus_posthoc` 和 `package_posthoc` 分别给出原流程和随包流程减各对照的配对差。首选差按人数报告。公布的 `published_v4` 是同一个模型给整个检验组的预测，与逐折拟合的 v4 特征对照不同。左右用公布的左侧概率，部位先在 11 类内归一，再算损失和八成名单。
- `separation` 先算每个部位对的同折 AUC，再分别对右侧 15 对、所有 28 对等权取平均。三种方法使用相同的可比人对，v4 固定的预测也按这些人对评分。按部位分层重抽时，三种方法、所有分法和部位对共用每个人的入样次数。

`origin-final` 先核对随包流程减线性模型的损失差和区间，再用固定种子 20270101 把全部检验组分成五折，试验组始终参与学习。入选的小网络用全部 314 人重训，每种方法平均五个种子的概率再调温，最后平均入选方法的联合概率。`runs/origin/final/` 保存清单、设置、标准化参数、温度和 safetensors 权重。训练命令重新载入整套组合并逐位核对概率。

## 考试与真人检验

先读 `infer/folds.py` 的 `Fold`。它保存每折的病人下标、分块中心和模型目录。每一行预测必须和原病人及起点对应。

| 任务 | 读代码的次序 |
|---|---|
| 检查物理和推断 | 仓库根目录的 `checks/__main__.py` 调用 `checks/simulation/physics.py` 或 `checks/clinical/inference.py`，由 `checks/report.py` 记录每项标准、实测值和结论。 |
| 检查模拟误差 | `audit/runner.py` 组织流程。`audit/worlds.py` 改变同一批人的模拟条件，`audit/controls.py` 准备对照权重，`audit/exam.py` 预测，`audit/scoring.py` 评分。`audit/signals.py`、`audit/temperature.py` 和 `audit/alarm.py` 检查报警和调温。 |
| 原版五折比较 | `bench/runner.py` 注册模型，`bench/exam.py` 经 `bench/__init__.py` 中的接口交付训练数据并收回概率，`bench/scoring.py` 用相同试题比较成绩。[外接模型](guides/add-a-model.md)不需要改考场。 |
| 重算真人成绩 | `study/records.py` 核对两份公开文件，取出心跳和标签，`study/scoring.py` 打分。`bench/replay.py` 用已训练的六种内置模型预测。`checks/clinical/results.py` 把结果与 `study/` 里公布的汇总逐项比较。 |
| 解释结果 | `checks/clinical/gap.py` 比较真人与虚拟病人的部位差别，`checks/pages/figures.py` 画第一阶段报告的插图。两者用到的汇总在 `docs/numbers.json`。 |

左右与部位的共用评分在 `metrics/classification.py`。`metrics/bootstrap.py` 以病人为单位抽样，比较两种模型时使用同一批病人。评分细则见[真人成绩规格](specs/study.md)。

## 为什么这样设计

| 决定 | 理由 | 代价 |
|---|---|---|
| 位置用 48 块的概率表示，不直接预测坐标 | 一份波形可能对应相隔很远的两个起点，预测坐标会落在两者之间。分块可以同时保留两个候选，相加又能对照医生的部位名。 | 猜对分块时，块中心仍可能离起点较远。 |
| 激动时间和导联权重分开计算，合成波形时才相乘 | 换起点只改变激动次序，心脏和电极不动，每人的权重只算一次。含 40 个起点平均约 0.6 秒，M1 Pro 五个进程〔实测〕。 | 换姿势或移动电极要重算权重。 |
| 网络参数只用模拟波形更新，真人只用于选设置、校准和检验 | 能分清哪些成绩来自模拟，哪些来自真人。真人没有坐标标签，人数也不足。 | 模拟器的偏差会被网络学到。 |
| 训练时加两倍模拟器误差 | 试验组留一校准后的左右损失在 0、1、2 倍下依次为 0.413、0.350、0.325，取最低的一档〔实测〕。 | 候选名单变长，遇到某些传导变化时覆盖率下降更多。 |
| 保留信号进入快速层的高度上限 | 取消以后右束支阻滞和左侧早搏波形两项检查不通过，按事先写定的条件停止。 | 与公开的起搏测量矛盾，见[第一阶段报告的局限](research/first-stage.md#五局限)。 |
| 原五折训练的外接模型只实现 `fit` 和 `predict` | 分组、模拟条件和评分由考场统一管理，预测只收到乱序波形，评分再还原对应关系。 | 接口拦不住利用调用顺序的模型，需要审查实现。 |
| 真人检验的规则先写定，答案只打开一次 | 每看一次成绩再改模型，下一次成绩就受答案影响。 | 这批病人已经用过，新模型要找新病人验证。 |

## 文件放在哪里

- 根目录的 `data/` 是本地原始资料和试验组文件。包内的 `src/percuss/data/` 是读取代码。来源清单在 `src/percuss/sources.toml`。
- 运行目录 `runs/` 保存缓存、案例库、模型、图表和检查结果，`runs/logs/` 记录命令配置、环境和耗时。具体位置见[运行指南](guides/run.md)。
- 仓库提交源码、测试、文档和根目录 `study/` 中的[研究记录](../study/README.md)。除[随包模型和模拟示例](data.md)外，不提交训练产物。逐人记录不入库。
