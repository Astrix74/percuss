# Percuss

[English](README.en.md) · [架构导读](docs/architecture.md) · [文件与类](docs/code-map.md) · [研究计划](docs/roadmap.md)

Percuss 根据十二导联心电图估计室性早搏从心室哪里开始，并说明自己有多大把握。室性早搏是心室抢先发出电信号引起的一次心跳。

已知发生了一次早搏，Percuss 把心室分成 48 块，给出早搏从每一块开始的概率，48 个概率之和为 1，再汇总成左右与 15 个部位的概率。其中 11 个部位有明确的真人标签，可用来检验候选名单。神经网络只用模拟心电图训练，用 80 位真人校准概率，用另外 250 位真人检验。预测时只要一份心电图，不需要心脏影像。

仅供研究和教学，不能用于诊断。

## 能做到什么程度

![真人检验的主要结果](docs/figures/scores.png)

- **判断左右。** 234 人中判对 215 人（91.9%）。左侧 35/52，右侧 180/182，两侧正确率平均为 83.1%。只看 V2 一条波形的简单规则也判对 215 人，模型没有更准。
- **校准改善了这批人的候选名单。** 校准后，自称有 84% 可能包含真实部位的名单，实际有 86% 包含。校准前自称 85%，实际只有 67%。代价是名单从平均 3.8 个部位增至 5.0 个，左右分类的左侧漏判从 8 人增至 17 人。
- **还不能指出具体部位。** 202 人里第一名只答对 74 人，按左右和常见程度排序也能答对 69 人。86% 是候选名单的覆盖率。

**后续文献对照。** 在同一批 234 人上，按 Yoshida 公式自动读图也答对 215 人，其中左侧答对 48 人、右侧 167 人，两侧平均为 92.0%。这是事后探索，和原检验的单导联对照不同。[比较表](docs/research/comparisons.md)列出适用条件、配对区间与支持向量机结果。

48 块的位置只在模拟里检查过，真人检验的是左右和 11 个部位。病人来自一家医院。原因分析和全部局限见[技术报告](docs/report.md)。

## 开始使用

使用[随包模型和模拟示例](docs/data.md)无需下载真人数据。安装 [uv](https://docs.astral.sh/uv/) 后，在仓库根目录运行。

```sh
uv sync --locked --python 3.12
uv run percuss locate src/percuss/viewer/simulated-outflow.csv --fs 2000
```

终端给出左右判断或不下结论的原因，并列出候选部位，当前目录的 `report.html` 是可以离线打开的完整报告，`report.json` 保存数值。换成自己的十二导联 CSV 时，用 `--fs` 写明每秒采样次数，格式见[单人报告规格](docs/specs/viewer.md)。报告含心电波形，请妥善保管。

| 命令 | 用途 |
|---|---|
| `uv run percuss locate` | 分析一份心电图。 |
| `uv run percuss explore` | 写出互动页面，点选起点，看激动次序、心电图和模型的判断。 |
| `uv run percuss bench export`、`baseline`、`evaluate` | [外部模型独立答卷](docs/guides/benchmark.md)，可单独测左右、11 或 15 个部位、模拟 48 块。 |
| `uv run percuss bench` | [原五折考场](docs/guides/add-a-model.md)，按折训练并比较 48 块模型。 |
| `uv run percuss quiz` | 给大语言模型出题并评分，见[小考场指南](docs/guides/llm-quiz.md)。 |
| `uv run percuss fetch`、`build`、`train` | 下载数据，生成虚拟病人，训练网络，见[运行指南](docs/guides/run.md)。 |
| `uv run python -m checks results` | 从公开的原始记录重算真人成绩，与公布的数字逐项比较。 |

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
| 问题、方法、结果和局限 | [技术报告](docs/report.md) |
| 代码怎样组织，为什么这样设计 | [架构](docs/architecture.md) |
| 每个模块承诺什么行为 | [规格](docs/specs/README.md) |
| 数据来源和许可 | [数据](docs/data.md) |
| 公开论文的方法在同一批人上表现如何 | [文献对照](docs/research/comparisons.md) |
| 怎样从头重做 | [运行指南](docs/guides/run.md) |
| 真人检验当时的约定和原始结果 | [study/](study/README.md) |
| 本地开源准备做了哪些核查 | [验收记录](docs/release.md) |
| 怎样参与 | [贡献指南](CONTRIBUTING.md) |

代码采用 [MIT 许可证](LICENSE)。原始资料和衍生成果见[来源与许可](THIRD_PARTY.md)。引用信息见 [CITATION.cff](CITATION.cff)。
