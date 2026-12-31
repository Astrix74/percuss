"""把重算的汇总与仓库里公布的数字逐项比较，供真人成绩、文献对照和部位差别检查共用。

由 uv run python -m checks results、gap、literature 等调用，差异列在终端。
"""

from numbers import Integral, Real
from pathlib import Path
from typing import Any

# 第一阶段报告用到、但没有写进 study/ 的汇总。study/ 是检验当时的记录，不再改动。
NUMBERS = Path("docs/numbers.json")
# 公布的数字来自双精度计算，拟合逻辑回归时不同环境可能在末几位有差别。
TOLERANCE = 1e-4


def rounded(value: Any) -> Any:
    """公布时只保留四位小数，不同机器的末位误差不影响阅读。"""
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(value, 4) if isinstance(value, float) else value


def compare(
    published: dict, computed: dict, *, tolerance: float = TOLERANCE
) -> tuple[int, list[str]]:
    """逐层比较 JSON 结构。只有浮点量允许容差，人数和布尔结论不可混用。"""
    wrong: list[str] = []
    missing = object()

    def visit(a: object, b: object, path: str) -> int:
        """返回比较的叶子数，缺项或类型不符时标明首个不同的节点。"""
        if isinstance(a, dict) and isinstance(b, dict):
            return sum(
                visit(a.get(k, missing), b.get(k, missing), f"{path}/{k}")
                for k in a.keys() | b.keys()
            )
        if isinstance(a, list) and isinstance(b, list):
            from itertools import zip_longest

            return sum(
                visit(x, y, f"{path}/{i}")
                for i, (x, y) in enumerate(zip_longest(a, b, fillvalue=missing))
            )
        if isinstance(a, bool) or isinstance(b, bool):
            same = a is b
        elif isinstance(a, float):
            same = isinstance(b, Real) and abs(a - float(b)) <= tolerance
        elif isinstance(a, int):
            same = isinstance(b, Integral) and a == b
        else:
            same = type(a) is type(b) and a == b
        if not same:
            wrong.append(path)
        return 1

    return visit(published, computed, ""), sorted(wrong)


def check(title: str, published: dict, computed: dict) -> bool:
    """在终端写出比较过的项数，列出不一致的路径，全部一致时返回真。"""
    total, wrong = compare(published, computed)
    print(f"{title}共 {total} 项，{len(wrong)} 项与公布的数字不一致。")
    for key in wrong:
        print("  " + key)
    return not wrong
