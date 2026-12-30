"""论文里每个数字来自哪项汇总？uv run python -m checks paper 生成 paper/numbers.tex 和双语矢量图。"""

import json
import math
import re
from pathlib import Path
from typing import NamedTuple

PAPER = Path("paper")
SOURCES = {
    path.stem: path
    for path in [
        *Path("docs/research").glob("*.json"),
        Path("docs/numbers.json"),
        Path("study/results.json"),
        Path("study/bench-results.json"),
    ]
}
COMMAND = re.compile(r"\\(val|pct|points|ci|cipct|cipoints)\b")
ARGUMENTS = re.compile(r"\s*\{([^{}]+)\}\s*\{([0-9]+)\}")


class Request(NamedTuple):
    """同一路径用不同命令或精度排印时，分别生成定义。"""

    command: str
    path: str
    digits: int


def requests(source: Path) -> dict[Request, str]:
    """跳过正文注释，保留每个取数命令首次出现的文件名和行号。"""
    text = re.sub(r"(?<!\\)%[^\n]*", "", source.read_text(encoding="utf-8"))
    found = {}
    for match in COMMAND.finditer(text):
        where = f"{source}:{text.count(chr(10), 0, match.start()) + 1}"
        args = ARGUMENTS.match(text, match.end())
        if not args:
            raise ValueError(f"{where} 取数命令需要汇总路径和小数位数。")
        found.setdefault(Request(match[1], args[1], int(args[2])), where)
    return found


def format_number(value: float, digits: int, scale: int = 1, unit: str = "") -> str:
    """用数学模式印负号，四舍五入成零时去掉负号。"""
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("不是有限的数字")
    text = f"{value * scale:.{digits}f}"
    if float(text) == 0:
        text = text.removeprefix("-")
    return rf"\ensuremath{{{text}}}{unit}"


def render(item: Request, data: dict) -> str:
    """从指定文件逐层查键或数组下标，区间只使用公布的两个端点。比例印成百分数或百分点。"""
    name, *keys = item.path.split(".")
    if name not in data:
        data[name] = json.loads(SOURCES[name].read_text(encoding="utf-8"))
    value = data[name]
    while keys:
        key = keys.pop(0)
        if isinstance(value, list):
            value = value[int(key)]
        else:
            # 名单门槛等键本身带小数点，例如 levels.0.8.claimed。
            while key not in value and keys:
                key += "." + keys.pop(0)
            value = value[key]
    if item.command.startswith("ci"):
        low, high = value["ci95"] if "ci95" in value else value["ci"]
        values = [low, high]
    else:
        values = [value]
    scale = 100 if item.command.endswith(("pct", "points")) else 1
    unit = r"\%" if item.command.endswith("pct") else ""
    return r"\rangejoin{}".join(
        format_number(v, item.digits, scale, unit) for v in values
    )


def definitions(sources: list[Path]) -> str:
    """合并两版正文的请求，按固定顺序输出。找不到数字时指出请求所在的行。"""
    locations = {k: v for source in sources for k, v in requests(source).items()}
    lines = ["% 由 uv run python -m checks paper 生成，请勿手改。"]
    data = {}
    for item, where in sorted(locations.items()):
        try:
            result = render(item, data)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"{where} 取数失败，路径为 {item.path}。") from error
        name = f"paper@{item.command}@{item.path}@{item.digits}"
        lines.append(rf"\expandafter\def\csname {name}\endcsname{{{result}}}")
    return "\n".join(lines) + "\n"


def generate() -> None:
    """正文只读汇总，作图无需启动 TeX。"""
    from checks.pages.paper_figures import draw

    text = definitions([PAPER / f"paper.{lang}.tex" for lang in ("zh", "en")])
    (PAPER / "numbers.tex").write_text(text, encoding="utf-8")
    draw(PAPER / "figures")
