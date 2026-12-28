# 怎样读这次研究的记录

先看[终考结果](results.md)，再按需要核对规则和数字。这里保存研究当时的记录。当前开发依据是[模块规格](../docs/specs/README.md)，日常检查命令见[贡献指南](../CONTRIBUTING.md)。

## 文件清单

| 文件 | 用途 |
|---|---|
| [protocol.md](protocol.md) | 主评分细则、事前预期、演练规则，以及模拟检查、版本选择和报警实验的历史结果。 |
| [bench.md](bench.md) | 比较六种模型的原约定，以及看过模拟与试验组结果后增加的等宽对照。 |
| [pilot_patients.json](pilot_patients.json) | 84 人试验组的固定公开编号。 |
| [frozen.json](frozen.json) | 主评分冻结时的提交、软件环境和输入校验值。 |
| [bench-models.json](bench-models.json) | 六模型补充评分的文件清单、校验值和试验组部位次序。 |
| [results.md](results.md) | 面向读者的结论、限制、预期与事后统计。 |
| [results.json](results.json) | 主评分的汇总数值和差值区间。 |
| [bench-results.json](bench-results.json) | 六模型补充评分的汇总。 |
| `recheck/final_score.py`、`recheck/final_compare.py` | 独立评分计算和结果比较。 |
| `recheck/final_exam.py`、`recheck/final_bench_exam.py` | 主评分和六模型补充评分的独立复算入口。 |
| [recheck/results.json](recheck/results.json) | 主评分独立复算的数值。 |

**冻结记录对应本地标签 `final-exam`**，提交为 `0327c4f11594f3e4cc4b0a4122327a3e60174b8c`。其中的校验值与当前代码和 `protocol.md` 不一致是正常的。终考后协议补记了考试状态，代码也有整理。不要按当前文件更新校验值。

## 评分细则里的“设计第 N 节”在哪里

它指本地标签 `final-exam` 中的 `docs/design.md`。旧链接按原文保留。用以下只读命令核对历史原文，或按表查看现在的说明。

```sh
git show final-exam:docs/design.md
git show final-exam:docs/physics.md
git show final-exam:study/protocol.md
```

| 设计稿原章节 | 现在读哪里 |
|---|---|
| 1、1.1–1.3 目标、问题和相关研究 | [概览](../docs/overview.md) |
| 2、2.1、2.2 使用与输入，11、11.1 查看器及格式 | [查看器计划](../docs/specs/viewer.md) |
| 2.2 重做研究 | [运行指南](../docs/guides/run.md) |
| 3、3.1–3.2 结构和数据 | [架构](../docs/architecture.md) |
| 4.1、4.2、4.4–4.6 心脏、躯干、左右、部位和分块 | [解剖](../docs/specs/anatomy.md) |
| 4.3、7.1 个体差别与案例 | [模拟](../docs/specs/simulate.md) |
| 5、5.1–5.7 物理，13.1 真人对照 | [物理](../docs/specs/physics.md)、[传导试验](../docs/research/conduction.md)、[历史核对](../docs/research/physics.md) |
| 6、6.1–6.2 分拍和处理 | [信号](../docs/specs/signal.md) |
| 7.2–7.6 训练、校准、分组与单人答案 | [推断](../docs/specs/infer.md) |
| 8 分不清地图 | [后续计划](../docs/roadmap.md) |
| 9、9.1–9.10 错误分析 | [规则](../docs/specs/audit.md)、[模拟世界](../docs/research/worlds.md)、[报警试验](../docs/research/alarm.md) |
| 9.11 换模型比较 | [通用考场](../docs/specs/bench.md) |
| 10、10.1–10.4 真人检验 | [终考](../docs/specs/study.md) |
| 12 设计时的试验 | [早期训练结果](../docs/research/training.md) |
| 13、13.3 进度和扩展 | [后续计划](../docs/roadmap.md) |
| 13.2 课程论文 | 仅保留在标签中。 |
| 14、15 局限、数据和许可 | [数据说明](../docs/data.md) |
| 16 工程要求 | [贡献指南](../CONTRIBUTING.md) |
