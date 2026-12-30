"""从源码说明生成可点击的文件和类索引，不导入模型或执行实验。

运行 uv run python -m checks catalog 更新 docs/code-map.md 和 docs/code-map-checks.md。
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs/code-map.md"
CHECKS = ROOT / "docs/code-map-checks.md"
SECTIONS = {
    "": "入口与文件",
    "anatomy": "一、心脏、躯干和分块",
    "physics": "二、从起点到电位",
    "signal": "三、统一两种来源的心跳",
    "simulate": "四、构建虚拟病人和案例库",
    "data": "五、开发组数据",
    "infer": "六、训练、校准和单人推断",
    "metrics": "七、计算指标",
    "audit": "八、改变模拟条件并追查错误",
    "study": "九、复算真人检验",
    "learn": "十、用真人波形学习左右和部位",
    "bench": "十一、接入和比较模型",
    "viewer": "十二、单人报告",
    "quiz": "十三、大语言模型离线试题",
}


def index(folder: Path) -> list[str]:
    """每份文件一行，列出该文件直接定义的类。"""
    lines = ["", "| 文件 | 职责 | 主要类型及用途 |", "|---|---|---|"]
    for path in sorted(folder.glob("*.py")):
        module = ast.parse(path.read_text(encoding="utf-8"))
        file = path.relative_to(ROOT)
        types = []
        for node in module.body:
            if isinstance(node, ast.ClassDef):
                types.append(
                    f"[`{node.name}`](../{file}#L{node.lineno})　{summary(node)}"
                )
        entries = "<br>".join(types) or "—"
        lines.append(f"| [`{path.name}`](../{file}) | {summary(module)} | {entries} |")
    return lines


def summary(node: ast.Module | ast.ClassDef) -> str:
    """使用文件或类说明的首段，避免说明和实现维护两份。"""
    note = ast.get_docstring(node)
    if not note:
        raise ValueError("请补充文件和类的用途说明")
    return note.splitlines()[0].replace("|", "&#124;")


def catalog() -> str:
    """按读者使用路径列出安装包里的文件和类。"""
    lines = [
        "# 文件与类速查",
        "",
        "先读[架构导读](architecture.md)看调用顺序。这里按包查源码，点击类名可跳到定义。破折号表示文件没有顶层类。前端文件见[网页部分](architecture.md#网页源码)，研究检查和测试见[另一份速查](code-map-checks.md)。",
        "",
        "本表由 `uv run python -m checks catalog` 从 Python 文件和类说明生成。",
    ]
    for folder, title in SECTIONS.items():
        lines += [
            "",
            f"## {title}",
            "",
            f"`src/percuss/{folder + '/' if folder else ''}`",
        ]
        lines += index(ROOT / "src/percuss" / folder)
    return "\n".join(lines) + "\n"


def checks_catalog() -> str:
    """列出不随安装包分发的研究检查、测试和历史复算。"""
    lines = [
        "# 研究检查与测试速查",
        "",
        "这些文件不随安装包分发，安装包的文件见[文件与类速查](code-map.md)。",
        "",
        "本表由 `uv run python -m checks catalog` 从 Python 文件和类说明生成。",
    ]
    for folder, title in [
        ("checks", "命令入口、公用工具与迁移实验"),
        ("checks/simulation", "模拟心跳可信吗？"),
        ("checks/clinical", "只学过虚拟病人的模型在真人上怎样？"),
        ("checks/cause", "模拟为什么夸大了右侧部位的差别？"),
        ("checks/patients", "一批虚拟病人顶得上多少位真人？"),
        ("checks/origin", "用真人训练能不能更准？"),
        ("checks/bench", "外部模型怎样参加评测？"),
        ("checks/pages", "网页和插图的数据从哪里来？"),
        ("tests", "测试"),
        ("study/recheck", "历史独立复算，仅供核对"),
    ]:
        lines += ["", f"## {title}", "", f"`{folder}/`"]
        lines += index(ROOT / folder)
    return "\n".join(lines) + "\n"


def write_catalog() -> None:
    """从源码重建两份速查。"""
    TARGET.write_text(catalog(), encoding="utf-8")
    CHECKS.write_text(checks_catalog(), encoding="utf-8")
