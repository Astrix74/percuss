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
        *(
            path
            for path in (ROOT / "docs").rglob("*.md")
            if path.relative_to(ROOT / "docs").parts[0] not in {"archive", "reference"}
        ),
    ]
)
MODULES = [p for p in DOCUMENTS if p.parent == SPECS and p.name != "README.md"]


def test_document_lengths() -> None:
    """不改写已登记的研究规则，原设计稿在分层合并后删除。"""
    for path in DOCUMENTS:
        if path in RECORDS or path == ROOT / "docs/design.md":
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
        references = set(re.findall(r"\btest_\w+\b", path.read_text(encoding="utf-8")))
        assert references <= names, f"{path} 引用了不存在的测试：{references - names}"
