"""离线核对项目文档与规格中的验证依据，不导入研究代码。"""

import ast
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "docs/specs"
RECORDS = {ROOT / "study" / name for name in ("protocol.md", "bench.md", "results.md")}
DOCUMENTS = sorted(
    [
        *ROOT.glob("*.md"),
        *(ROOT / "study").rglob("*.md"),
        *(ROOT / "docs").rglob("*.md"),
    ]
)
MODULES = [p for p in DOCUMENTS if p.parent == SPECS and p.name != "README.md"]


def test_document_lengths() -> None:
    """保留已登记的长协议，其余文档按各自的行数上限检查。"""
    for path in DOCUMENTS:
        if path == ROOT / "study/protocol.md":
            continue
        limit = 120 if path == ROOT / "README.md" else 250
        count = len(path.read_text(encoding="utf-8").splitlines())
        assert count <= limit, f"{path} 有 {count} 行，上限为 {limit}"


def test_document_links() -> None:
    """检查行内链接、图片和引用定义的目标文件，跳过外部网址和页内定位。"""
    for path in DOCUMENTS:
        if path in RECORDS:
            continue
        body = path.read_text(encoding="utf-8")
        for link in re.findall(
            r"(?:\]\(\s*|^\s*\[[^]]+\]:\s*)<?([^>\s)]+)", body, re.MULTILINE
        ):
            url = urlsplit(link)
            if url.scheme or url.netloc or not url.path:
                continue
            target = path.parent / unquote(url.path)
            assert target.is_file(), f"{path} 链接的文件不存在：{link}"


def test_spec_ids() -> None:
    """编号在所有模块间唯一，每份规格至少有一条规则。"""
    seen: dict[str, Path] = {}
    assert MODULES
    for path in MODULES:
        ids = re.findall(
            r"^\|\s*([A-Z]+-\d+)\s*\|", path.read_text(encoding="utf-8"), re.MULTILINE
        )
        assert ids, f"{path} 没有编号规则"
        for rule in ids:
            assert rule not in seen, f"{rule} 同时出现在 {seen[rule]} 和 {path}"
            seen[rule] = path


def test_spec_test_names() -> None:
    """按函数定义核对验证列，测试文件改名不影响规格。"""
    names = {
        node.name
        for source in (ROOT / "tests").rglob("test_*.py")
        for node in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for path in MODULES:
        references = set(
            re.findall(r"(?<!\.)\btest_\w+\b", path.read_text(encoding="utf-8"))
        )
        assert references <= names, f"{path} 引用了不存在的测试：{references - names}"


def definitions(body: list[ast.stmt], prefix: str) -> set[str]:
    """收集模块及类直接定义的名字，不执行源码。"""
    names = set[str]()
    for node in body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            name = f"{prefix}.{node.name}"
            names.add(name)
            if isinstance(node, ast.ClassDef):
                names.update(definitions(node.body, name))
        elif isinstance(node, ast.Assign):
            names.update(
                f"{prefix}.{t.id}" for t in node.targets if isinstance(t, ast.Name)
            )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(f"{prefix}.{node.target.id}")
    return names


def test_documented_names() -> None:
    """核对文中的包、模块、类、方法和函数全名。"""
    source = ROOT / "src"
    names = set[str]()
    for path in (source / "percuss").rglob("*.py"):
        parts = path.relative_to(source).with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        names.add(module)
        names.update(
            definitions(ast.parse(path.read_text(encoding="utf-8")).body, module)
        )
    for doc in DOCUMENTS:
        body = doc.read_text(encoding="utf-8")
        refs = set(re.findall(r"\bpercuss(?:\.[a-zA-Z_]\w*)+", body, re.ASCII))
        assert refs <= names, f"{doc} 引用了不存在的名字：{refs - names}"


def test_documented_paths() -> None:
    """源码路径相对仓库或包根，独立复算脚本相对研究记录目录。"""
    package = ROOT / "src/percuss"
    for doc in DOCUMENTS:
        body = doc.read_text(encoding="utf-8")
        # 链接目标按文档相对路径由 test_document_links 检查，正文路径按包根检查。
        body = re.sub(r"\[[^\]]*\]\([^)]+\)", "", body)
        paths = set(re.findall(r"\b[\w./-]+\.py\b", body, re.ASCII))
        paths.update(re.findall(r"`((?:src|checks|tests)/[\w./-]*)`", body))
        if doc == ROOT / "docs/architecture.md":
            paths.update(set(re.findall(r"`(\w+/)`", body)) - {"runs/"})
        if doc == ROOT / "docs/guides/add-a-model.md":
            paths.discard("my_locator.py")  # 由读者按示例创建，另有命令测试。
        for ref in paths:
            roots = [ROOT, package]
            if doc.parent == ROOT / "study":
                roots.extend([doc.parent, doc.parent / "recheck"])
            assert any(
                (root / ref).is_dir() if ref.endswith("/") else (root / ref).is_file()
                for root in roots
            ), f"{doc} 引用了不存在的路径：{ref}"


def test_catalog() -> None:
    """文件与类导航不许漏包、漏类或保留已失效的行号。"""
    from checks.catalog import (
        CHECKS,
        ROOT,
        SECTIONS,
        TARGET,
        catalog,
        checks_catalog,
    )

    packages = {p.parent.name for p in (ROOT / "src/percuss").glob("*/__init__.py")}
    assert packages == set(SECTIONS) - {""}
    assert TARGET.read_text(encoding="utf-8") == catalog()
    checks = checks_catalog()
    assert CHECKS.read_text(encoding="utf-8") == checks
    for path in (ROOT / "checks").rglob("*.py"):
        assert f"](../{path.relative_to(ROOT)})" in checks
