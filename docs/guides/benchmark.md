# 用自己的模型参加 Bench

你可以只做左右判断，也可以给出一整份部位概率。模型能读写 JSON Lines 就能参加，使用任何语言和推理框架都可以。先用模拟小样跑通接口，再选正式数据。见[评分协议](../specs/benchmark.md)和[实测结果](../research/bench-v2.md)。

## 五分钟跑一轮

在仓库根目录执行以下命令。主办方用已安装的 Percuss 出卷和评分。中间两行分别模拟外部参测者、内置参照方法。每次换一个新的输出目录，所有方法使用同一个输入文件。

```sh
uv sync --locked --python 3.12
uv run percuss bench export --task side --out runs/example/exam
python3 -I -S examples/bench_predict.py runs/example/exam/inputs.jsonl runs/example/mine.jsonl
uv run percuss bench baseline --name yoshida --inputs runs/example/exam/inputs.jsonl --out runs/example/control.jsonl
uv run percuss bench evaluate --key runs/example/exam/private/key.json --predictions runs/example/mine.jsonl --against runs/example/control.jsonl --json runs/example/score.json
```

- **出卷方**保管 `private/key.json`。给参测者单独复制 `inputs.jsonl`，不要给整个目录。不要把临床波形或答案上传到模型服务。独立进程不能保证盲测，正式合作时用隔离环境运行，限制可见文件。
- **参测者**只读输入，提交一份答卷。[示例](../../examples/bench_predict.py)在关闭第三方包的 Python 中也能运行。它只看 V3 正负峰，用来演示接口。换成自己的 `classify`，同时改模型名、版本、训练信息和输出形式。波形按原样读，题号随回答原样返回。
- **评分方**只用评分依据和答卷。可省略 `--against` 单独打分，省略 `--json` 会把汇总写到标准输出。每次重新导出都会产生新题号和新顺序。保留原卷及两份答卷，才能逐次复核。

小样中左右和分块各有 48 题，部位任务各 19 题。小样来自同一批虚拟病人，覆盖有限，仅用于接口检查。随包的网络参与过模拟研究，禁用它们来考模拟卷。

## 试卷和答卷

每行一个 UTF-8 JSON 对象。试卷首行给出 `protocol`、`task`、`dataset`、`fold`、`classes`、`size`。分块题还有本折 48 个三维中心 `centers`，单位 mm。其余每行只有 `id` 和 `x`。后者为 16 行、每行 40 个采样值，间隔 5 毫秒。前 8 行是早搏，后 8 行是同一个人的正常拍，分别按 I、II、V1 到 V6 排列。已按拍归一化，详见[波形规格](../specs/signal.md)。

答卷头和两条示意回答如下。实际使用时由程序对输入文件原始字节计算 SHA-256，换入真实题号，写齐全部题。

```jsonl
{"protocol":"percuss-bench-v2","task":"side","model":"demo-net","version":"1","input_sha256":"此处填输入文件的64位十六进制摘要","training":"simulation","clinical_use":[],"kind":"probability"}
{"id":"题号一","prediction":{"left":0.3,"right":0.7}}
{"id":"题号二","prediction":null}
```

| 字段 | 如何填写 |
|---|---|
| `training` | `fixed` 固定公式，`simulation` 只用模拟拟合，`real` 只用真人拟合，`hybrid` 两者都用来拟合。 |
| `clinical_use` | 空数组表示未用真人。用过就列出全部用途，`fit` 拟合、`selection` 选模型或参数、`calibration` 校准概率。仅用真人校准模拟模型时，仍填写 `simulation` 并声明校准。 |
| `kind` | 整卷选一种。选 `label` 时每题交一个类别字符串，例如 `"left"` 或分块的 `"0"`。选 `probability` 时按试卷的类名交完整映射。概率各在 0 到 1 之间，合计与 1 相差最多 0.000001。 |
| `prediction` | 可以显式交 `null` 表示放弃。题号允许乱序，每题恰好一行。漏行、重复、越界、非有限数和异卷直接报错。 |

输入摘要防止串卷，不能证明训练来源。另行保留训练数据版本、划分、代码版本、种子、权重和选参记录，检查是否见过相同的人或模拟解剖。模型不得利用题序、编号或其他题目猜答案。

## 选任务，读成绩

| 任务 | 主要问题 | 报告怎么读 |
|---|---|---|
| `side` | 来自左边还是右边？ | 看 `balanced_accuracy`。分别算左右答对比例，再各占一半。用 `per_class` 查看答错和放弃的人数。 |
| `site11` | 已知属于 11 类时，哪个部位最像？ | `accuracy` 是首选命中率。交概率还能看 `log_loss`，给真类的概率越小，扣分越多。 |
| `site15` | 同一批题，放宽到 15 类会怎样？ | 看首选命中率、额外四类被首选的次数 `outside_top1`、它们占的平均概率 `outside_mass`。没有这四类的真人真值可验证。 |
| `patch48` | 能否找到模拟起点附近的块？ | 除命中率还看 `median_mm`，即最高分块中心到真实起点的距离中位数。真人没有坐标，不能参加。 |

先读 `counts` 中的人数或拍数变化，再读 `metrics.answer_rate` 作答率。全体命中率包含放弃，`accuracy_answered` 只看已答题。多类概率另看 `coverage80` 和 `size80`。把概率从高到低相加至至少 80%，分别看名单实际命中比例和已答题的平均名单长度。总把所有候选都给出，很容易覆盖正确部位。

`--against` 要求同一张卷、相同训练来源和真人用途。`difference.estimate` 为当前方法减参照方法，左右比平衡准确率，其他任务比首选命中率。0.03 表示高 3 个百分点。区间按人配对重抽，不涵盖重新训练的变化，也无法证明两个模型拿到了相同的训练预算。

## 真实实验

想看完整的训练、交卷与核对过程，可以直接复算[三个外部方法的 11 类实验](../research/external-sites.md)。这些研究脚本需要额外材料，独立评测接口本身不依赖第三方网络。

**正式模拟。** 先按[运行指南](run.md)生成完整的五折数据。下面演示第 0 折，其余四折分别导出。每折都必须换成本折权重。旧版[训练接口](add-a-model.md)仍可按相同的留出条件训练自定义 48 类模型。

```sh
uv run percuss bench export --dataset simulation --fold 0 --task patch48 --out runs/sim0/exam
uv run percuss bench baseline --name fold-cnn --inputs runs/sim0/exam/inputs.jsonl --out runs/sim0/cnn.jsonl
uv run percuss bench evaluate --key runs/sim0/exam/private/key.json --predictions runs/sim0/cnn.jsonl
```

**公开真人资料。** 先核对[数据条款和原件](../data.md)。仅限获准的本地事后分析。此前已经分析过这批人，不能据此宣称独立验证。试卷去掉原始编号后仍含真人波形，按原数据的要求保管。

```sh
uv run percuss bench export --dataset otva --task site15 --archive data/otva/PVCVTRawECGData.zip --diagnosis data/otva/Diagnosis.xlsx --out runs/real15/exam
uv run percuss bench baseline --name cnn-calibrated --inputs runs/real15/exam/inputs.jsonl --out runs/real15/cnn.jsonl
uv run percuss bench evaluate --key runs/real15/exam/private/key.json --predictions runs/real15/cnn.jsonl
```

`uniform` 在所有卷上交均匀概率。左右卷允许 `yoshida`、`betensky`、`he` 三种自动公式。真人左右卷另有开发组拟合的 `v2`。真人三个任务可用 `cnn` 和 `cnn-calibrated`。模拟全量卷可用 `fold-cnn`。不同来源分别出成绩，解释时说明各自用过的数据。
