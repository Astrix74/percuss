"""按包的职责检查所有静态导入，防止底层代码反过来依赖考场。"""

import ast
from collections.abc import Iterator
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

# 从底层到入口，同一行的模块属于同一层。
LAYERS = [
    ("run", "sources"),
    ("anatomy",),
    ("physics",),
    ("signal",),
    ("simulate",),
    ("data",),
    ("metrics",),
    ("infer",),
    ("audit",),
    ("study",),
    ("learn",),
    ("bench", "quiz", "viewer"),
    ("cli",),
]


def imports(path: Path, package: str) -> Iterator[tuple[int, str]]:
    """找出模块和函数里的导入，把相对路径还原成完整包名。"""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                yield node.lineno, name.name
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for name in node.names:
                yield node.lineno, f"{module}.{name.name}"


def test_layer_dependencies() -> None:
    """检查包内每条导入，失败时列出文件、行号和它所依赖的层。"""
    root = Path(__file__).resolve().parents[1] / "src" / "percuss"
    level = {name: i for i, group in enumerate(LAYERS) for name in group}
    violations = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        source = relative.with_suffix("").parts[0]
        if source != "__init__" and source not in level:
            violations.append(f"{relative} 未在 LAYERS 中登记")
            continue
        package = ".".join(("percuss", *relative.parent.parts))
        for line, module in imports(path, package):
            if not module.startswith("percuss."):
                continue
            target = module.split(".")[1]
            if (
                source in {"bench", "quiz", "viewer"}
                and target in {"bench", "quiz", "viewer"}
                and target != source
            ):
                violations.append(
                    f"{relative}:{line} 入口 {source} 不应依赖入口 {target}"
                )
            elif target not in level or level[target] > level.get(source, -1):
                violations.append(
                    f"{relative}:{line} 从 {source} 层导入了 {target} 层（{module}）"
                )
    assert not violations, "\n".join(violations)


def test_checks_dependencies() -> None:
    """按研究目录合并模块，顶层工具各算一个节点，任意长度的循环都不允许。"""
    root = Path(__file__).resolve().parents[1] / "checks"
    graph = TopologicalSorter[str]()
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        source = relative.with_suffix("").parts[0]
        package = ".".join(("checks", *relative.parent.parts))
        for _, module in imports(path, package):
            if module.startswith("checks."):
                target = module.split(".")[1]
                if target != source:
                    graph.add(source, target)
    graph.prepare()
