# 让大语言模型回答早搏定位题

小考场把早搏和正常心跳写成数字，请模型估计早搏来自左侧的概率，以及 11 个部位各自的概率。出题和评分都在本机离线完成，Percuss 不会把题目发给大语言模型。

## 先用模拟题检查格式

安装见[运行指南](run.md)。在仓库根目录执行以下命令。

```sh
uv run percuss quiz make --out runs/quiz
```

目录里有两份文件。`questions.jsonl` 每行有一个题号 `id` 和一道完整的题目 `prompt`。`key.json` 存放正确答案、对照和题目文件的校验值，留在本地。每次出题会生成新的题号后缀，请保留原来的两份文件。另出一卷时换一个目录。

模拟题每个部位一道，仅用于检查格式。模型答对几道都不能说明它在真人身上的表现。

## 逐题调用并保存原话

每题新开对话，只发送这一题的 `prompt`，不给工具、文件、其他题目或历史消息。不要把题号、评分依据或对照交给模型。记录模型名称、版本和调用设置，便于解释结果。

下面的 Python 示例只需自行实现 `ask`。它应返回模型的完整回复文本。保存脚本后，在仓库根目录执行 `uv run python 脚本路径 runs/quiz`，将“脚本路径”换成实际路径。

```python
"""每题单独调用一次模型，将题号和回复按行写入新文件。"""

import json
import sys
from pathlib import Path


def ask(prompt: str) -> str:
    """新开无工具的对话，只发送 prompt，返回原话。"""
    raise NotImplementedError("请填入所选模型的调用方法。")


folder = Path(sys.argv[1])
with (
    (folder / "questions.jsonl").open(encoding="utf-8") as source,
    (folder / "answers.jsonl").open("x", encoding="utf-8") as target,
):
    for line in source:
        question = json.loads(line)
        reply = ask(question["prompt"])
        row = {"id": question["id"], "reply": reply}
        print(json.dumps(row, ensure_ascii=False), file=target, flush=True)
```

答案文件每行只写 `id` 和 `reply` 两个文本字段。下面是虚构的格式示例，实际题号从本次题目文件读取。

```json
{"id":"001-12ab34cd","reply":"{\"left\":0.4,\"sites\":{\"LCC\":0.4,\"LC\":0.6}}"}
```

`left` 在 0 到 1 之间。`sites` 用题目里的英文代号，省略的部位算 0。概率非负，总和在 0.95 至 1.05 之间，评分时再除以总和。模型可以返回 `{"no_answer":true}`。回复中的说明文字和代码围栏可以保留，不要人工改答案。

## 评分

```sh
uv run percuss quiz score runs/quiz/answers.jsonl --key runs/quiz/key.json --json runs/quiz/summary.json
```

省略 `--json` 时只在终端打印。编号重复、编号不认识或行格式不合法时，按报错行号检查答案文件。题目校验失败时请找回原卷。

缺少的题、主动放弃和无效回答分别计数。只有一个合格对象时，左右和部位分开判定。一项有效，另一项也可能无效。未作答的项目按试验组比例评分，保留在分母中。程序只输出汇总。

## 换成真人题

先阅读[数据来源和许可](../data.md)。**把真人题发给在线模型前，请确认数据条款和模型服务的数据处理条款允许这样做。** 即使去掉编号，波形仍来自病人。保管好原始文件、题目、评分依据和答卷，不要上传仓库。若条款不清楚，请只用模拟题测试在线服务。

在本机准备好原始压缩包和诊断表后，用实际路径替换下面的路径。程序校验文件后直接在内存里读取。逐题调用和评分时把目录改为 `runs/quiz-real`。

```sh
uv run percuss quiz make --archive /path/PVCVTRawECGData.zip --diagnosis /path/Diagnosis.xlsx --out runs/quiz-real
```

去掉试验组后，250 人中有 234 人检出两种心跳，参与左右评分。其中 202 人有这 11 类部位的记录，参与部位评分。

- 左侧概率达到一半判左。AUC 衡量模型能否把真实左侧的病人排在真实右侧的病人前面，越高越好。对数损失越低越好，答错时越有把握，损失越大。全部猜右把左侧概率设为 0。只看 V2 使用早搏 V2 导联的 R 波占比。
- 部位按概率从高到低排到累计至少八成。看名单盖住多少人时，也要看名单平均有多长。左右加人数采用随包模型的左右概率，在每侧按试验组各部位人数加一后的比例分配。
- 比较被测模型和只看 V2 的结果时，同一批人配对重抽 2000 次。差值的 95% 区间包含 0 时，没有看出差别。

这批公开资料已用于[真人检验](../../study/results.md)，可能进入过大语言模型的训练资料。小考场的结果不能作为独立验证，也不能说明模型能否读心电图图片。详细规则见[小考场规格](../specs/quiz.md)。
