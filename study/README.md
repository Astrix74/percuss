# 真人检验的记录

先看[结果](results.md)，再按需要核对规则和数字。这里保存 2026 年 12 月 28 日那次检验的约定和成绩，除本页和[后来补充的统计](results.md#打开以后才加的统计)以外不再改动。

| 文件 | 用途 |
|---|---|
| [results.md](results.md) | 面向读者的结论、限制、事前预期与后来补充的统计。 |
| [results.json](results.json)、[bench-results.json](bench-results.json) | 主要成绩和六种模型的汇总，由程序生成。 |
| [protocol.md](protocol.md) | 打开数据以前写定的评分细则和预期，以及模拟检查、版本选择和报警实验的约定。 |
| [bench.md](bench.md) | 比较六种模型的约定，以及看过模拟与试验组结果后增加的对照。 |
| [pilot_patients.json](pilot_patients.json) | 84 人试验组的公开编号，程序运行时也读取它。 |
| [frozen.json](frozen.json)、[bench-models.json](bench-models.json) | 当时固定的提交、软件环境、模型文件和校验值。 |
| `recheck/` | 当时另写的一套评分程序和它算出的数值，用来与正式程序对照。 |

## 核对这些数字

`uv run python -m checks results` 用当前代码从公开的原始记录重算，与两份汇总逐项比较，步骤见[运行指南](../docs/guides/run.md)。

当时的代码、设计稿和一次性的开考程序保存在两个标签里。`frozen.json` 中的校验值对应标签 `final-exam`，与当前代码不同是正常的。`recheck/` 读取当时留在本机的逐人数据，不能直接在仓库里运行，要连同标签 `study-record` 中的代码一起看。

| 标签 | 内容 |
|---|---|
| `final-exam` | 打开数据以前固定的代码、评分细则和设计稿 `docs/design.md`。评分细则里的“设计第 N 节”指这份设计稿。 |
| `study-record` | 整理成当前版本以前的完整仓库，包括冻结、演练和中断恢复的程序，以及逐条的实验记录。 |

```sh
git show final-exam:docs/design.md
```
