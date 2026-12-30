"""复算 Doste 等论文补充材料 S1 的八张已发表混淆矩阵，不重训模型。"""

import json
import sys
from fractions import Fraction
from pathlib import Path

from sklearn.metrics import accuracy_score, balanced_accuracy_score

from checks.transfer_lock import save


def metrics(cells: list[int], support: tuple[int, int]) -> dict:
    """用精确分数和独立展开后的分类评测核对相同的四个计数。"""
    if len(cells) != 4 or any(type(v) is not int or v < 0 for v in cells):
        raise ValueError("矩阵必须是四个非负整数")
    a, b, c, d = cells
    if min(support) <= 0 or (a + b, c + d) != support:
        raise ValueError("行与原表支持数不同或存在空侧")
    left, right = Fraction(a, a + b), Fraction(d, c + d)
    balanced, accuracy = (left + right) / 2, Fraction(a + d, sum(cells))
    truth, predicted = [], []
    for k, count in enumerate(cells):
        truth.extend([k // 2] * count)
        predicted.extend([k % 2] * count)
    if (
        abs(balanced_accuracy_score(truth, predicted) - float(balanced)) > 1e-12
        or abs(accuracy_score(truth, predicted) - float(accuracy)) > 1e-12
    ):
        raise ArithmeticError("独立实现与计数法不一致")
    return {
        "n": sum(cells),
        "balanced": float(balanced),
        "accuracy": float(accuracy),
        "left": float(left),
        "right": float(right),
        "exact_balanced": str(balanced),
    }


def main(folder: Path) -> None:
    """保留每项舍入差，不根据得分切换分母或行列。"""
    dataset = json.loads((folder / "counts.json").read_text())
    result = {}
    for section, test, *row in dataset["rows"]:
        key = f"{section}_{test}"
        if key in result or test not in ("DS-334", "DS-31"):
            raise ValueError("来源重复或不明确")
        m = metrics(row[:4], (77, 256) if test == "DS-334" else (19, 12))
        names = ["balanced", "left", "right", "accuracy", "balanced"]
        diffs = [m[k] - v for k, v in zip(names, row[4:], strict=True)]
        result[key] = {
            **m,
            "table2": row[4],
            "differences": diffs,
            "pass": max(map(abs, diffs)) <= 0.005 + 1e-12,
        }
    if len(result) != 8:
        raise ValueError("补充表应有八份矩阵")
    save(folder / "results.json", result)
    print("Panels passing:", sum(v["pass"] for v in result.values()), "of", len(result))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
