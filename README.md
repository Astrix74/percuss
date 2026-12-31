# Percuss

[English](README.en.md) · [架构导读](docs/architecture.md) · [文件与类](docs/code-map.md) · [研究计划](docs/roadmap.md)

Percuss 研究一个问题：神经网络能不能根据十二导联心电图判断室性早搏从心室的哪里开始。室性早搏是心室抢先发出电信号引起的一次心跳。

输入一份同时有早搏和正常心跳的心电图，Percuss 给出起点在左侧的概率，以及它属于流出道 11 个部位中每一个的概率。流出道是血液离开心室时经过的区域。预测不需要心脏影像。

仅供研究和教学，不能用于诊断。

[中文论文](https://github.com/Astrix74/percuss/releases/download/v0.1.0/percuss-zh.pdf) · [English paper](https://github.com/Astrix74/percuss/releases/download/v0.1.0/percuss-en.pdf) · [下载 v0.1.0](https://github.com/Astrix74/percuss/releases/tag/v0.1.0)

## 能做到什么程度

网络用 314 位病人的真实心电图训练，其中一组先在虚拟病人上训练过。成绩来自 234 人的五次交叉验证，每个人都由没有见过他的网络评分。事先指定的主要对照是线性模型，它在相同的分组里训练。随包权重最后用全部 314 人训练，没有另外的病人可以检验它。

| | 随包的做法 | 线性模型 | 第一阶段的网络 |
|---|---:|---:|---:|
| 部位损失，越低越好（202 人） | **1.673** | 1.736 | 1.782 |
| 第一名就是真实部位（202 人） | 80.0 | 73.8 | 74 |
| 名单包含真实部位（202 人） | 85.8% | 85.0% | 85.6% |
| 名单平均列出几个部位 | 4.3 | 4.4 | 5.0 |
| 左侧判对（52 人） | 42.4 | 42.2 | 35 |
| 右侧判对（182 人） | 178.2 | 177.6 | 180 |

左右以 0.5 为分界。前两列的人数是五次的平均，所以有小数。第一阶段的网络只学过虚拟病人，概率用 80 位真人校准，它没有用这 234 人训练过，所以只评一次。

- **部位概率更准，幅度不大。** 损失衡量给正确部位的概率够不够高。差值是 −0.063，95% 区间 −0.116 至 −0.011。给线性模型也做概率校准以后，差值缩小到 −0.049，区间 −0.104 至 0.002，不能确认。
- **判断左右没有看出比线性模型更准。** 两者都判对约 220 人。网络有八成以上把握的约 204 人里，约 197 人判对。
- **右侧的部位仍然难分。** 在全部 202 人中，第一名约有六成答错，应当看整个名单。没有看出网络比线性模型更会区分右侧各部位。

病人都来自一家医院，这批人的答案以前公开看过，所以这不是独立验证。[结果页](docs/research/origin-network.md)写明全部对照、输入分析和局限。

### 两种模型

| 模型 | 用什么训练 | 用在哪里 |
|---|---|---|
| origin-v5 | 314 位真人，其中一组网络先用虚拟病人训练 | `percuss locate` 的单人报告 |
| layerspeed-v4 | 4500 位虚拟病人的 18 万次早搏，再用 80 位真人校准概率 | 互动页面、小考场、48 块考场 |

layerspeed-v4 是项目的第一阶段，当时先固定模型和规则，再用 250 位没有参与开发的病人检验，见[第一阶段报告](docs/research/first-stage.md)。

## 开始使用

使用[随包模型和模拟示例](docs/data.md)无需下载真人数据。安装 [uv](https://docs.astral.sh/uv/) 后，在仓库根目录运行。

```sh
uv sync --locked --python 3.12
uv run percuss locate src/percuss/viewer/simulated-outflow.csv --fs 2000
```

终端给出左右判断或不下结论的原因，并列出候选部位，当前目录的 `report.html` 是可以离线打开的完整报告，`report.json` 保存数值。换成自己的十二导联 CSV 时，用 `--fs` 写明每秒采样次数，格式见[单人报告规格](docs/specs/viewer.md)。记录里要同时有早搏和正常心跳，缺少任一种时程序会停止并说明原因。报告含心电波形，请妥善保管。

| 命令 | 用途 |
|---|---|
| `uv run percuss locate` | 分析一份心电图。 |
| `uv run percuss explore` | 写出互动页面，点选起点，看激动次序、心电图和虚拟病人模型的判断。 |
| `uv run percuss bench export`、`baseline`、`evaluate` | [外部模型独立答卷](docs/guides/benchmark.md)，可单独测左右、11 或 15 个部位、模拟 48 块。 |
| `uv run percuss bench` | [原五折考场](docs/guides/add-a-model.md)，按折训练并比较 48 块模型。 |
| `uv run percuss quiz` | 给大语言模型出题并评分，见[小考场指南](docs/guides/llm-quiz.md)。 |
| `uv run percuss fetch`、`build`、`train` | 下载数据，生成虚拟病人，训练网络，见[运行指南](docs/guides/run.md)。 |
| `uv run python -m checks results` | 从公开的原始记录重算第一阶段的真人成绩，与公布的数字逐项比较。 |
| `uv run python -m checks origin` | 重算上表的交叉验证，参数见[结果页](docs/research/origin-network.md#怎样重算)。 |

## 让你的模型参加评测

用随包模拟小样即可尝试。中间一步仅使用 Python 标准库，换成自己的程序也可以。评分方保管答案，只把输入文件交给模型。

```sh
uv run percuss bench export --task side --out runs/first/exam
python3 -I -S examples/bench_predict.py runs/first/exam/inputs.jsonl runs/first/answers.jsonl
uv run percuss bench evaluate --key runs/first/exam/private/key.json --predictions runs/first/answers.jsonl
```

[评分规则](docs/specs/benchmark.md) · [文件格式与完整例子](docs/guides/benchmark.md) · [同批病例和模拟五折实测](docs/research/bench-v2.md) · [三种外部方法的具体部位对照](docs/research/external-sites.md)

## 文档

| 想了解 | 读 |
|---|---|
| 论文的中文版和英文版，怎样排印 | [paper/](paper/README.md) |
| 用真人训练的网络，方法、结果和局限 | [结果](docs/research/origin-network.md)、[方案](docs/research/origin-network-plan.md) |
| 只用虚拟病人训练的第一阶段 | [报告](docs/research/first-stage.md) |
| 全部试验的索引 | [研究记录](docs/research/README.md) |
| 代码怎样组织，为什么这样设计 | [架构](docs/architecture.md) |
| 每个模块承诺什么行为 | [规格](docs/specs/README.md) |
| 数据来源和许可 | [数据](docs/data.md) |
| 公开论文的方法在同一批人上表现如何 | [文献对照](docs/research/comparisons.md) |
| 怎样从头重做 | [运行指南](docs/guides/run.md) |
| 真人检验当时的约定和原始结果 | [study/](study/README.md) |
| 下载发行包、核对内容与运行环境 | [发布说明](docs/release.md) |
| 怎样参与 | [贡献指南](CONTRIBUTING.md) |

代码采用 [MIT 许可证](LICENSE)。原始资料和衍生成果见[来源与许可](THIRD_PARTY.md)。引用信息见 [CITATION.cff](CITATION.cff)。
