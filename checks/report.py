"""逐项比较原始数值，表格只在展示时舍入。"""

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from percuss.run import write_json


@dataclass(frozen=True)
class Check:
    """保存一个检查项和它的原始阈值，供终端和 JSON 使用。"""

    name: str
    actual: float | None
    op: Literal["≥", "≤", "<", "="]
    limit: float | None
    unit: str = ""
    group: Literal["required", "pvc_width", "sinus"] = "required"
    old_window: float | None = None

    @property
    def passed(self) -> bool | None:
        """按检查项指定的比较符号判断原始值，避免舍入影响结果。"""
        if self.actual is None:
            return None
        if self.limit is None:
            raise ValueError(f"{self.name} 未提供阈值")
        return (
            math.isfinite(self.actual)
            and {
                "≥": self.actual >= self.limit,
                "≤": self.actual <= self.limit,
                "<": self.actual < self.limit,
                "=": self.actual == self.limit,
            }[self.op]
        )

    def line(self, show_old: bool) -> str:
        """输出可直接放进报告的表格行。"""

        def render(x: float) -> str:
            """百分数展示两位小数，极小的非零误差使用科学计数法。"""
            if self.unit == "%":
                return (
                    f"{x * 100:.2f}"
                    if abs(x) >= 0.00005 or x == 0
                    else f"{x * 100:.3g}"
                ) + "%"
            return f"{x:.6g}{self.unit}"

        if self.actual is None:
            limit = "留一人数对照" if self.limit is None else render(self.limit)
            return f"| {self.name} | {self.op} {limit} | — | 未运行 |"
        if self.limit is None:
            raise ValueError(f"{self.name} 未提供阈值")
        old = ""
        if show_old:
            value = "—" if self.old_window is None else render(self.old_window)
            old = f" {value} |"
        return f"| {self.name} | {self.op} {render(self.limit)} | {render(self.actual)} |{old} {'通过' if self.passed else '未通过'} |"


def report(stage: str, runs: Path, rows: list[Check], **details: object) -> bool:
    """同时写出机器可读的逐项结果和终端检查表。"""
    show_old = any(row.old_window is not None for row in rows)
    lines = [
        "| 检查项 | 标准 | 实际 | 旧窗（仅列示） | 结果 |"
        if show_old
        else "| 检查项 | 标准 | 实际 | 结果 |",
        "|---|---:|---:|---:|---|" if show_old else "|---|---:|---:|---|",
        *(row.line(show_old) for row in rows),
    ]
    table = "\n".join(lines)
    print(table, flush=True)
    passed = all(row.passed for row in rows)
    write_json(
        runs / "check" / f"{stage}.json",
        dict(
            stage=stage,
            passed=passed,
            checks=[dict(**asdict(row), passed=row.passed) for row in rows],
            table=table,
            **details,
        ),
    )
    return passed
