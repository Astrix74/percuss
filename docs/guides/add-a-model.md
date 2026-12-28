# 接入自己的定位模型

通用考场负责划分训练与考试数据，给模型打分。你只需提供一个能无参数创建的 Python 类。每一折都新建实例，只给它本折的模拟训练数据。先按[运行指南](run.md)准备正式案例库、五折权重和错误分析结果。README 的小规模案例库不能用于考试。

## 可运行的例子

把下面的代码保存为仓库根目录的 `my_locator.py`。这个模型只统计各块在训练集中出现的次数，每块加一次，避免某块概率为零。它给所有病人同一份答案，可以用来检查接口。

```python
import numpy as np


class Prior:
    name = "prior"

    def fit(self, x, patch, fold):
        counts = np.bincount(patch, minlength=48) + 1
        self.prob = counts / counts.sum()

    def predict(self, x):
        return np.tile(self.prob, (len(x), 1))
```

在仓库根目录运行。冒号前是可导入的模块名，后面是类名。

```sh
PYTHONPATH="$PWD" uv run percuss bench --model my_locator:Prior
```

考场先核对内置对照 `cnn`，再考 `prior`。看 `runs/bench/prior/card.json` 和汇总表 `runs/check/bench-tables.md`。再次运行同一命令，程序核对已有概率并复用完整成绩。

## 换成你的计算

接口定义见 `percuss.bench.Locator`。以下数组都是 NumPy 数组，`n` 是本次调用的样本数。

| 成员 | 约定 |
|---|---|
| `name` | 各折相同的独立名称。可用字母、数字、下划线、点、短横线，不能以点或短横线开头。忽略大小写后不能与内置名称重复。 |
| `fit(x, patch, fold)` | `x` 的形状为 `[n, 16, 40]`。`patch` 是长度为 `n` 的整数数组，每个编号在 0 至 47 之间。`fold` 为 0 至 4。把训练结果保存在实例中。 |
| `predict(x)` | 只看同样格式的波形，按输入顺序返回 `[n, 48]`。第 k 列是第 k 块的概率，列号从 0 开始。 |

前八路是早搏，后八路是同一人的正常心跳。各组依次为 I、II、V1 至 V6。每路 40 点，相邻 5 ms，幅度已经[归一化](../specs/signal.md)。缺少正常心跳时后八路填零。

`percuss.bench.validate` 要求每个概率都是非负有限实数，每行总和与 1 相差不超过 0.000001。给细分部位打分时还要能在这些部位上重新归一化。模型不能利用输入顺序猜测标签，也不能用考试结果选参数。

要对齐内置网络的训练条件，可用 `100 + fold` 作种子，在训练时对浮点 PyTorch 张量调用 `percuss.infer.network.augment(batch, 2, True)`。它给模拟波形加入[两倍模拟器误差](../decisions/noise.md)。预测时不调用它。

考场把类的来源和源码文件校验值记在模型目录的 `model.json`。修改源码后请换一个 `name`，避免复用旧成绩。比较成绩时同时看覆盖率和平均候选数，详见[考场规格](../specs/bench.md)。外接模型只能参加公开考试，本轮真人终考已经结束。大语言模型不需要训练，另有[小考场](../specs/quiz.md)的计划。
