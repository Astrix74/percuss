# 研究检查与测试速查

这些文件不随安装包分发，安装包的文件见[文件与类速查](code-map.md)。

本表由 `uv run python -m checks catalog` 从 Python 文件和类说明生成。

## 命令入口、公用工具与迁移实验

`checks/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../checks/__init__.py) | 研究检查和随包数据的生成程序，只在源码仓库里使用，不随包安装。 | — |
| [`__main__.py`](../checks/__main__.py) | 用 uv run python -m checks <名称> 运行研究检查。结果写入各模块说明中的文件或终端。 | [`Command`](../checks/__main__.py#L18)　每条命令登记名称、帮助、执行函数和仅供它使用的参数组。 |
| [`catalog.py`](../checks/catalog.py) | 从源码说明生成可点击的文件和类索引，不导入模型或执行实验。 | — |
| [`distribution.py`](../checks/distribution.py) | 核对源码包和 wheel，在隔离目录用已安装的命令生成离线成果。 | — |
| [`published.py`](../checks/published.py) | 把重算的汇总与仓库里公布的数字逐项比较，供真人成绩、文献对照和部位差别检查共用。 | — |
| [`report.py`](../checks/report.py) | 逐项比较原始数值，表格只在展示时舍入。 | [`Check`](../checks/report.py#L15)　保存一个检查项和它的原始阈值，供终端和 JSON 使用。 |
| [`transfer.py`](../checks/transfer.py) | 用同一份十一类概率拆开左右与同侧损失，按固定构成比较两域。 | — |
| [`transfer_grid.py`](../checks/transfer_grid.py) | 在双重解剖留出上逐模型评分，汇总训练波动及置信度和先验的独立对照。 | — |
| [`transfer_lock.py`](../checks/transfer_lock.py) | 冻结每批研究的计划、代码、输入指纹和环境，在运行前再次核对。 | — |
| [`transfer_models.py`](../checks/transfer_models.py) | 冻结输入与训练日程，在相同折上拟合外部对照及分层概率校准。 | — |
| [`transfer_paper.py`](../checks/transfer_paper.py) | 复算 Doste 等论文补充材料 S1 的八张已发表混淆矩阵，不重训模型。 | — |
| [`transfer_rebuild.py`](../checks/transfer_rebuild.py) | 隔离运行第二份从原始资料开始的实现，待其结束后才比较汇总。 | [`Compare`](../checks/transfer_rebuild.py#L15)　保留不一致字段名及最大绝对差，不输出临床个体。 |
| [`transfer_run.py`](../checks/transfer_run.py) | 在固定公开队列和双重留出解剖上重建同一权重的首轮概率与损失。 | — |
| [`transfer_truth.py`](../checks/transfer_truth.py) | 用可枚举的独立标量真值验证构成、分层区间和重复抽样的适用边界。 | — |

## 模拟心跳可信吗？

`checks/simulation/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../checks/simulation/__init__.py) | 模拟心跳可信吗？见 docs/research/physics.md，用 uv run python -m checks physics 复算。 | — |
| [`comparison.py`](../checks/simulation/comparison.py) | 生成 CT 心脏与躯干的全组合对照，所有真人输入只来自试验组。 | — |
| [`physics.py`](../checks/simulation/physics.py) | 复核解析解、两种独立场算法、刚体旋转和全部心脏的起搏形态。 | — |
| [`plots.py`](../checks/simulation/plots.py) | 生成本地逐例分拍核查图和模拟、真人中位波形对照。 | — |

## 只学过虚拟病人的模型在真人上怎样？

`checks/clinical/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../checks/clinical/__init__.py) | 只学过虚拟病人的模型在真人上怎样？见 docs/report.md，用 uv run python -m checks results 复算。 | — |
| [`gap.py`](../checks/clinical/gap.py) | 比较真人和虚拟病人的部位差别，查明细分部位为什么认不出来。只输出汇总，不写逐人数值。 | — |
| [`inference.py`](../checks/clinical/inference.py) | 只读五折模拟考试与五个正式网络，复核分组、误差、覆盖和真人留一成绩。 | — |
| [`literature.py`](../checks/clinical/literature.py) | 按两份事后方案，在相同病例上比较公开公式和模拟训练的左右分类器。 | — |
| [`pairs.py`](../checks/clinical/pairs.py) | 分别生成互动页的 v4 部位比较和单人报告的交叉验证汇总。 | — |
| [`results.py`](../checks/clinical/results.py) | 从公开原始记录重算真人成绩，与仓库里公布的汇总逐项比较。 | — |
| [`v2.py`](../checks/clinical/v2.py) | 将主模型和只看 V2 的一元逻辑回归在同一批试验病人上配对比较。 | — |

## 模拟为什么夸大了右侧部位的差别？

`checks/cause/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../checks/cause/__init__.py) | 模拟为什么夸大了右侧部位的差别？用 uv run python -m checks cause 重算 docs/research/site-gap.md 和 fast-layer.md 的表格，汇总见同目录 cause.json。 | — |
| [`anova.py`](../checks/cause/anova.py) | 同一部位内，起点、解剖和传导各解释多少波形或宽度方差？checks cause --part anova 在留出人群上逐项删除，汇总写入 docs/research/cause.json。 | — |
| [`cases.py`](../checks/cause/cases.py) | 让摆放、传导和躯干对照使用相同的虚拟病人和起点。checks cause 的逐拍结果只写到 runs/cause/recomputed/。 | [`Paths`](../checks/cause/cases.py#L22)　分开只读的解剖、案例库和本次运行的中间文件。<br>[`Case`](../checks/cause/cases.py#L56)　一位虚拟病人的固定解剖、传导参数、姿势、电极和三组起点。 |
| [`chest.py`](../checks/cause/chest.py) | 肺和心腔血液怎样放进同一个躯干？checks cause --part torso 用公开 CT 重建肺形，在 runs/cause/recomputed/ 下保存点云。 | — |
| [`factors.py`](../checks/cause/factors.py) | 固定姿势、电极或传导，比较同一人同一起点的右侧早搏。checks cause --part factors 把配对波形存入 runs/cause/recomputed/factors/。 | — |
| [`fast_layer.py`](../checks/cause/fast_layer.py) | 哪种快速层规则能同时符合导管测量、阻滞与人群波形？checks cause --part regions 依次比较七组，汇总写到 docs/research/cause.json。 | — |
| [`learning.py`](../checks/cause/learning.py) | 分清两道题：相同人数下哪组更好学，增加训练人数是否仍有收益。checks cause --part learning 把两种分类器的成绩分别写进 docs/research/cause.json。 | — |
| [`paired.py`](../checks/cause/paired.py) | 同一个人换了规则会怎样？checks cause 的配对分析按人重抽，保留每次抽到的全部心跳，汇总写到 docs/research/cause.json。 | — |
| [`population.py`](../checks/cause/population.py) | 人群比例和起点离中心的距离能解释多出的分散吗？checks cause --part population 重加权正式案例库，汇总写到 docs/research/cause.json。 | [`LibrarySample`](../checks/cause/population.py#L14)　保留右侧每拍在案例库中的人和列，按人赋权、按拍取波形和位置。 |
| [`regions.py`](../checks/cause/regions.py) | 改变快速层后，起搏时长、束支阻滞和人群波形能否同时符合测量？checks cause --part regions 的结果存入 runs/cause/recomputed/regions/。 | — |
| [`rules.py`](../checks/cause/rules.py) | 哪一片内膜允许早搏进入快速层，速度该怎样分布？checks cause --part regions 用七种图计算激动时间，统计见 docs/research/cause.json。 | [`Entry`](../checks/cause/rules.py#L13)　按心室原始网格和瓣膜距离区分四种进入区域。<br>[`Speed`](../checks/cause/rules.py#L22)　速度分别取定稿范围、稀疏区范围或同一分位的两种速度。<br>[`Rule`](../checks/cause/rules.py#L31)　每组只指定改变的进入范围、速度分布和是否替换浅层心肌。<br>[`Propagation`](../checks/cause/rules.py#L104)　只重建传播图，起搏、正常激动和阻滞沿用正式模拟器。 |
| [`run.py`](../checks/cause/run.py) | 哪些因素使右侧部位的差别偏大？uv run python -m checks cause 可分项续算配对试验，只把汇总写入 docs/research/cause.json。 | — |
| [`spread.py`](../checks/cause/spread.py) | 部位名标错能否解释分散，模拟与真人差别的方向是否相同？checks cause --part spread 重建结果页各自的抽样，写入 docs/research/cause.json。 | — |
| [`stats.py`](../checks/cause/stats.py) | 分开部位之间和同一部位内的分散。checks cause 用同一套真人权重比较各组，在 docs/research/cause.json 只报告汇总。 | [`Spread`](../checks/cause/stats.py#L58)　各部位中心与全体均值之差形成部位间方差，逐拍相对各自中心的偏差形成部位内方差。<br>[`Sample`](../checks/cause/stats.py#L102)　一侧有明确部位的双拍人群，部位顺序与模拟起点一致。<br>[`Cohort`](../checks/cause/stats.py#L121)　保留全部双拍波形与试验组掩码，不保存病人编号。 |
| [`torso.py`](../checks/cause/torso.py) | 只换躯干电导率，比较均匀组织和同时加入肺与血液。checks cause --part torso 保存两种网格的波形到 runs/cause/recomputed/torso/。 | — |
| [`volume.py`](../checks/cause/volume.py) | 加入肺和心室血液后，右侧分散是否减小？checks cause --part torso 先核对边界元与两种网格，再把配对差写入 docs/research/cause.json。 | — |

## 一批虚拟病人顶得上多少位真人？

`checks/patients/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../checks/patients/__init__.py) | 一批虚拟病人顶得上多少位真人？见 docs/research/patient-value.md，用 uv run python -m checks value 复算。 | — |
| [`groups.py`](../checks/patients/groups.py) | 为“虚拟病人值多少真人”组好彩排卷和真人卷，运行后只保存汇总。 | — |
| [`recheck.py`](../checks/patients/recheck.py) | 复核虚拟病人的价值，另写一套求解，并用多组随机初值重复网络对照。 | — |
| [`value.py`](../checks/patients/value.py) | 回答一批虚拟病人顶得上多少位真人，规则见 docs/research/patient-value-plan.md。 | [`Group`](../checks/patients/value.py#L25)　一道考题的全部病人。scores 和 features 按名称存放不同来源，行号与病人一致。<br>[`Arm`](../checks/patients/value.py#L44)　一种做法打开哪一份网络答案、哪一份波形，None 表示关闭。 |

## 用真人训练能不能更准？

`checks/origin/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../checks/origin/__init__.py) | 用真人训练能不能更准？见 docs/research/origin-network.md，用 uv run python -m checks origin 复算。 | — |
| [`final.py`](../checks/origin/final.py) | 按预定的随包流程在全部双拍记录上选方法、训练并核对保存的模型。 | — |
| [`founder.py`](../checks/origin/founder.py) | 按 ECGFounder 的十二导联实现提取分类前特征，原作者为 Shenda Hong 等。 | [`Conv`](../checks/origin/founder.py#L43)　两端补零，使卷积后时间长度等于原长除以步长向上取整。<br>[`Block`](../checks/origin/founder.py#L65)　每个残差块有三层卷积和通道门控。按作者设置，保留归一化参数但前向不用。<br>[`Stage`](../checks/origin/founder.py#L93)　一段包含若干同宽残差块。<br>[`Founder`](../checks/origin/founder.py#L111)　固定十二导联的七段网络，直接输出分类层之前的 1024 个数。 |
| [`models.py`](../checks/origin/models.py) | 给同一批训练者拟合频率、公式、线性对照和两种小网络。 | [`Regression`](../checks/origin/models.py#L24)　按三个输出分别拟合，未提供特征时只看人数。公式只拟合左右。<br>[`Average`](../checks/origin/models.py#L94)　对独立拟合的五组随机特征取联合概率平均。 |
| [`run.py`](../checks/origin/run.py) | 从公开原件重建双拍人群，核对随包模型，再按折运行可续算的训练。 | — |
| [`scores.py`](../checks/origin/scores.py) | 汇总留出概率，在每人五次损失取平均后按人配对重抽。 | — |
| [`selection.py`](../checks/origin/selection.py) | 只按训练折内的留出概率挑选方法，再把所选规则应用到外折。 | — |
| [`split_unit.py`](../checks/origin/split_unit.py) | 只把分折单位从人换成心搏，首选准确率差多少？ | [`Beats`](../checks/origin/split_unit.py#L33)　每一行是一拍，标签和试验组标记仍按人保存。 |
| [`transfer.py`](../checks/origin/transfer.py) | 从选中的早搏构造两种十秒输入，为固定网络和五个随机网络缓存无标签特征。 | [`FeatureChoice`](../checks/origin/transfer.py#L116)　两个输入形式在相同内折上竞争，随机网络先平均概率再选形式。 |

## 外部模型怎样参加评测？

`checks/bench/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../checks/bench/__init__.py) | 外部模型怎样参加评测？见 docs/research/bench-v2.md，用 uv run python -m checks bench-v2 复算。 | — |
| [`demo.py`](../checks/bench/demo.py) | 从第零折提取每个分块首个模拟考试样本，不读真人，也不按模型结果选题。 | — |
| [`external_sites.py`](../checks/bench/external_sites.py) | 按预先写定的探索方案重训外部方法，经 Bench v2 交卷，仅保留汇总。 | — |
| [`history.py`](../checks/bench/history.py) | 只读核对六模型的历史预测、成绩和可选的逐折权重重放。 | — |
| [`quiz.py`](../checks/bench/quiz.py) | 固定生成十一道模拟题，或在临时目录用指定的两份资料核对公布的汇总。 | — |
| [`site_models.py`](../checks/bench/site_models.py) | 将三种外部方法与本地单拍网络拟合到相同的 11 类，预测只需要早搏波形。 | — |
| [`v2.py`](../checks/bench/v2.py) | 从两份公开原件或五折模拟库临时出卷，核对 v2 汇总，不保留逐人答卷。 | — |

## 网页和插图的数据从哪里来？

`checks/pages/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`__init__.py`](../checks/pages/__init__.py) | 网页和插图的数据从哪里来？见 docs/report.md，用 uv run python -m checks figures 复算。 | — |
| [`explore.py`](../checks/pages/explore.py) | 生成互动页面的模拟起点、五种条件下的波形和预先计算的模型答案。 | — |
| [`figures.py`](../checks/pages/figures.py) | 生成技术报告的插图。成绩只取自仓库里公布的汇总，心脏图由平均心脏重新计算。 | — |
| [`paper.py`](../checks/pages/paper.py) | 论文里每个数字来自哪项汇总？uv run python -m checks paper 生成 paper/numbers.tex 和双语矢量图。 | [`Request`](../checks/pages/paper.py#L23)　同一路径用不同命令或精度排印时，分别生成定义。 |
| [`paper_figures.py`](../checks/pages/paper_figures.py) | 从已公布的汇总重画两阶段设计及四项结果。uv run python -m checks paper 写入 paper/figures/。 | — |
| [`paper_labels.py`](../checks/pages/paper_labels.py) | 把论文插图的同一组标签译成两种语言。uv run python -m checks paper 输出到 paper/figures/。 | — |
| [`reference.py`](../checks/pages/reference.py) | 从平均心脏和平均躯干生成两页共用的心室网格、瓣膜和部位标签。 | — |
| [`style.py`](../checks/pages/style.py) | 技术报告和论文共用的颜色、字体和坐标轴。checks figures 和 checks paper 分别输出到 docs/figures/ 和 paper/figures/。 | — |

## 测试

`tests/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`conftest.py`](../tests/conftest.py) | 两个离线页面共用隔离的浏览器，记录脚本错误和额外请求。 | — |
| [`test_anatomy.py`](../tests/test_anatomy.py) | 检查各临床部位的分块与命名边界。 | — |
| [`test_anatomy_realdata.py`](../tests/test_anatomy_realdata.py) | 在本地公开网格上检查心脏连通性和电极位置。 | — |
| [`test_audit.py`](../tests/test_audit.py) | 核对考试世界、原模型权重和最近邻预测。 | — |
| [`test_audit_alarm.py`](../tests/test_audit_alarm.py) | 用人工分布验证熵、留出、调温梯度和按人计算的新增检出。 | — |
| [`test_bench.py`](../tests/test_bench.py) | 用合成波形检查模型接口、分折、配对比较和断点。 | — |
| [`test_bench_replay.py`](../tests/test_bench_replay.py) | 用合成权重检查六种内置模型的重放，以及同样大小的常见部位对照。 | — |
| [`test_benchmark.py`](../tests/test_benchmark.py) | 独立评测的协议契约、手算反例和命令行闭环。 | — |
| [`test_cause.py`](../tests/test_cause.py) | 用手算例核对部位配平、方差归因和快速层规则。uv run pytest tests/test_cause.py 在终端报告结果，无需真人或网格文件。 | — |
| [`test_checks_cli.py`](../tests/test_checks_cli.py) | 用 uv run pytest tests/test_checks_cli.py 核对研究命令的帮助和参数边界，结果显示在终端。 | — |
| [`test_checks_inference.py`](../tests/test_checks_inference.py) | 检查 V2 留一预测和物理不合格时的停止条件。 | — |
| [`test_checks_physics.py`](../tests/test_checks_physics.py) | 检查物理验收如何决定是否继续和是否输入正常心跳。 | — |
| [`test_data.py`](../tests/test_data.py) | 检查试验组名单怎样限制真人记录的提取范围。 | — |
| [`test_data_realdata.py`](../tests/test_data_realdata.py) | 用本地试验组核对分拍名单和宽度。 | — |
| [`test_docs.py`](../tests/test_docs.py) | 离线核对项目文档与规格中的验证依据，不导入研究代码。 | — |
| [`test_explore.py`](../tests/test_explore.py) | 检查离线教学页面、查表数据和自动选出的示例，默认测试只读随包文件。 | — |
| [`test_explore_browser.py`](../tests/test_explore_browser.py) | 在断网浏览器中用模拟数据检查选点、对照、模型答案和教学示例。 | — |
| [`test_explore_realdata.py`](../tests/test_explore_realdata.py) | 在平均心脏和平均躯干上独立重算教学页的起点、心电图和模型输入。 | — |
| [`test_external_sites.py`](../tests/test_external_sites.py) | 用手造数据检查外部方法移植、分组、参考对照和评分。 | — |
| [`test_infer.py`](../tests/test_infer.py) | 检查校准、输入对照和候选波形检索。 | — |
| [`test_infer_folds.py`](../tests/test_infer_folds.py) | 检查解剖留出、分块对齐和考试噪声。 | — |
| [`test_infer_network.py`](../tests/test_infer_network.py) | 检查训练误差、断点和恢复后的权重。 | — |
| [`test_infer_training.py`](../tests/test_infer_training.py) | 核对模拟训练与试验组的边界，以及根据留一损失选择误差档的规则。 | — |
| [`test_layers.py`](../tests/test_layers.py) | 按包的职责检查所有静态导入，防止底层代码反过来依赖考场。 | — |
| [`test_metrics.py`](../tests/test_metrics.py) | 检查按病人重抽的配对区间、并列处理和带权中位数。 | — |
| [`test_origin.py`](../tests/test_origin.py) | 用合成波形检查分层损失、逐人学习以及留出标签隔离。 | — |
| [`test_origin_founder.py`](../tests/test_origin_founder.py) | 离线核对十二导联预处理、权重边界、输入选取和留出标签隔离。 | — |
| [`test_origin_package.py`](../tests/test_origin_package.py) | 核对随包报告的人数、名单和最终网络的保存与重训。 | — |
| [`test_origin_selection.py`](../tests/test_origin_selection.py) | 用已知答案检查内折挑选、并列次序、联合概率平均和外折隔离。 | — |
| [`test_pairs.py`](../tests/test_pairs.py) | 用模拟记录和公开汇总独立核对部位比较，不读取真人留档。 | — |
| [`test_pairs_browser.py`](../tests/test_pairs_browser.py) | 在断网浏览器中核对两个页面的部位表、区间、候选标记和可读性。 | — |
| [`test_paper.py`](../tests/test_paper.py) | 用 uv run pytest tests/test_paper.py 离线核对两版正文、汇总路径和排印，不需要 TeX。 | — |
| [`test_papers.py`](../tests/test_papers.py) | 用合成波形独立核对两条文献公式、配对比较与缺测处理。 | — |
| [`test_patient_value.py`](../tests/test_patient_value.py) | 检查学习曲线的拟合、分组、换算和对照，全部使用人工数据。 | — |
| [`test_physics.py`](../tests/test_physics.py) | 用自动生成的心肌块和球面检查传播图、有限元、两种导联场和信号合成。 | — |
| [`test_quiz.py`](../tests/test_quiz.py) | 用模拟波形和临时制作的压缩包检查出题、答卷和汇总，不连接网络。 | — |
| [`test_reference_realdata.py`](../tests/test_reference_realdata.py) | 重新计算平均心脏，逐顶点核对内嵌的参考数据。 | — |
| [`test_report.py`](../tests/test_report.py) | 只用模拟波形核对离线报告的内容、安全转义和文件大小。 | — |
| [`test_signal.py`](../tests/test_signal.py) | 合成提前的宽心跳，检查噪声、单次出现和长间歇对分拍的影响。 | — |
| [`test_simulate.py`](../tests/test_simulate.py) | 检查虚拟病人的抽样顺序和案例库的版本隔离。 | — |
| [`test_sources.py`](../tests/test_sources.py) | 检查断点续传与压缩包成员的路径限制。 | — |
| [`test_split_unit.py`](../tests/test_split_unit.py) | 用 uv run pytest tests/test_split_unit.py 核对分折、标签置换和两种准确率，不读取真人记录。 | — |
| [`test_study.py`](../tests/test_study.py) | 真人记录的核对、配对抽样和评分边界。只用临时目录与合成数据。 | — |
| [`test_transfer.py`](../tests/test_transfer.py) | 用手算分布、小型交叉模拟和伪造输入核对迁移诊断与运行锁。 | — |
| [`test_transfer_grid.py`](../tests/test_transfer_grid.py) | 用无临床答案的合成输入核对训练、冻结校准、逆置换与跨折汇总。 | — |
| [`test_transfer_paper.py`](../tests/test_transfer_paper.py) | 用合成混淆计数验证发表成绩的独立复算。 | — |
| [`test_transfer_rebuild.py`](../tests/test_transfer_rebuild.py) | 独立复算交接测试，验证计数、摘要和数值不能互相抵消。 | — |
| [`test_viewer.py`](../tests/test_viewer.py) | 用合成记录核对单人命令、模型完整性和 JSON 的含义。 | — |
| [`test_viewer_browser.py`](../tests/test_viewer_browser.py) | 用隔离的 Chromium 断网打开报告。所有变体都从随包模拟记录生成。 | — |
| [`test_viewer_realdata.py`](../tests/test_viewer_realdata.py) | 用试验组原始记录逐人比较命令与研究流程，只保留汇总。 | [`Comparison`](../tests/test_viewer_realdata.py#L48)　汇总原采样率和降采样的选拍及概率差异。 |

## 历史独立复算，仅供核对

`study/recheck/`

| 文件 | 职责 | 主要类型及用途 |
|---|---|---|
| [`final_bench_exam.py`](../study/recheck/final_bench_exam.py) | 终考以后独立复算六种模型：只读留下的标签和六份概率，自己算覆盖、个数、同样大小只报常见部位的对照，区间按规则用种子 0。cnn 另与主评分留下的 2 倍五折概率核对。 | — |
| [`final_compare.py`](../study/recheck/final_compare.py) | 两份独立评分逐项相减。一次用演练，一次用 250 人的假数据，补上演练没有的缺正常心跳、80 人拟合和 40 人抽样。 | — |
| [`final_exam.py`](../study/recheck/final_exam.py) | 终考以后的独立复算：只读终考留下的心跳、标签和原始概率，用另写的程序重新评分，再与 study/results.json 逐项对照。 | — |
| [`final_score.py`](../study/recheck/final_score.py) | 只按 study/protocol.md 的“终考评分细则”另写的评分程序，不调用 percuss 里的校准和评分代码，用来和正式程序逐项对数。 | — |
