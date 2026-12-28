# 代码从哪里读

先读 `src/percuss/cli.py` 找到命令入口，再沿下面的流程追踪输入和输出。不了解心电图时先看[概览](overview.md)。以下包内路径都相对 `src/percuss/`。

## 依赖方向

表格从底层排到入口。模块只能导入本层或表中更靠上的层，可以跨层。`tests/test_layers.py` 中的 `test_layer_dependencies` 检查包内的静态导入。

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
| `study/` | 冻结资料，提取心跳并给终考评分。 |
| `bench/` | 通过统一接口比较不同模型。 |
| `viewer/` | 校验用户记录和随包模型，生成单人报告。 |
| `quiz/` | 把两种心跳写成文字，按题号读取大语言模型的回复，复用终考指标比较对照。 |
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

`percuss locate` 调用 `viewer/record.py` 校验 CSV，再由 `percuss.viewer.report` 选拍、核对随包模型，调用 `percuss.infer.locate.locate` 并生成 [JSON](specs/viewer.md)。`percuss.viewer.html` 转义同一份 JSON 后写入模板，生成不依赖其他文件的网页。

仓库根目录的 `viewer/` 保存前端源码。`main.ts` 负责报告，`explore.ts` 负责[互动页面](specs/explore.md)。两页共用 `heart.ts` 的心脏、`ecg.ts` 的波形、`shared.ts` 的播放器和部位名称，以及 `style.css` 的样式。

`checks/reference.py` 计算平均心脏网格、激动时间和报告演示波形，写入 `viewer/reference.json`。`checks/explore.py` 复用表面节点和波形截取函数，用错误分析模块的条件和随包模型计算 192 个起点的结果，写入 `viewer/explore.bin`。浏览器只读取数据、组合肢体导联和比较波形，无需运行物理或模型。

`checks/pairs.py` 生成[逐对部位比较](specs/pairs.md)，只把各部位人数、排序正确率、区间和分组汇总写进 `src/percuss/viewer/pairs.json`。两页都由 `viewer/pairs.ts` 读取这份内嵌数据。

`viewer/build.mjs` 用 Vite 打包 TypeScript 和 three.js，内嵌样式、脚本、参考数据和内容安全策略，生成 `src/percuss/viewer/report.html` 与 `src/percuss/viewer/explore.html`。两者随 wheel 安装，运行时不需要 Node。`percuss explore` 直接复制完整页面。修改前端后须[重建并核对两份文件](../CONTRIBUTING.md)。

```mermaid
flowchart TD
    A[十二导联记录] --> B[分拍并选出两类心跳]
    B -->|未找到可信早搏| C[停止定位]
    B -->|找到早搏| D[对齐并统一幅度]
    D --> E[预测分块概率]
    F[本地模型权重] --> E
    E --> G[校准并汇总部位和左右]
    G --> H[单人答案]
    D --> I[与模拟早搏比较]
    I --> H
```

- `signal/beats.py` 读记录，找形状相似的心跳组，从中选出早搏和正常心跳。没有可信早搏时由调用方停止。`signal/prepare.py` 把每组的中位波形转成一个 `Beat`，每拍八路，每路 40 点。正常心跳缺失时可传 `None`。
- `infer/locate.py` 依次加载五组权重，用 `infer/network.py` 做预测。对五组概率取平均后，调用 `infer/calibrate.py` 调整概率。`metrics/classification.py` 提供分块到部位的对应矩阵。
- `Answer` 保留各分块概率、左侧概率、候选部位、相似的模拟波形和不下结论的原因。调用方应先看 `abstain`。详细格式见[单人推断](specs/infer.md)。报告的候选名单与终考一样只在 11 类内计算，不能直接使用 `Answer.region` 的 15 类名单。

## 考试与终考

先读 `infer/folds.py` 的 `Fold`。它保存每折的病人下标、分块中心和模型目录。每一行预测必须和原病人及起点对应。

| 任务 | 读代码的次序 |
|---|---|
| 检查物理和推断 | 仓库根目录的 `checks/check.py` 调用 `checks/physics.py` 或 `checks/inference.py`，由 `checks/report.py` 记录每项标准、实测值和结论。 |
| 检查模拟误差 | `audit/runner.py` 组织流程。`audit/worlds.py` 改变同一批人的模拟条件，`audit/controls.py` 准备对照权重，`audit/exam.py` 预测，`audit/scoring.py` 评分。`audit/signals.py`、`audit/temperature.py` 和 `audit/alarm.py` 检查报警和调温。 |
| 比较模型 | `bench/runner.py` 注册模型，`bench/exam.py` 经 `bench/__init__.py` 中的接口交付训练数据并收回概率，`bench/scoring.py` 用相同试题比较成绩。[外接模型](guides/add-a-model.md)不需要改考场。 |
| 真人终考 | `study/exam.py` 控制冻结、取心跳和评分。`study/files.py` 封存文件，`study/history.py` 记录尝试。`study/records.py` 分开读波形和标签，`study/scoring.py` 返回汇总和逐人结果。`bench/final.py` 负责冻结的六模型补充评分。 |

左右与部位的共用评分在 `metrics/classification.py`。`metrics/bootstrap.py` 以病人为单位抽样，比较两种模型时使用同一批病人。一次终考的限制见[终考规格](specs/study.md)。

## 文件放在哪里

- 根目录的 `data/` 是本地原始资料和试验组文件。包内的 `src/percuss/data/` 是读取代码。来源清单在 `src/percuss/sources.toml`。
- 运行目录 `runs/` 保存缓存、案例库、模型、图表和检查结果，`runs/logs/` 记录命令配置、环境和耗时。具体位置见[运行指南](guides/run.md)。
- 仓库提交源码、测试、文档和根目录 `study/` 中的[研究记录](../study/README.md)。除[随包模型和模拟示例](data.md)外，不提交训练产物。逐人记录不入库。
