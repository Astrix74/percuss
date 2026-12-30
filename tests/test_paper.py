"""用 uv run pytest tests/test_paper.py 离线核对两版正文、汇总路径和排印，不需要 TeX。"""

import json
import re
from pathlib import Path

import pytest

from checks.pages.paper import PAPER, SOURCES, definitions, format_number, requests

SOURCES_TEX = [PAPER / f"paper.{lang}.tex" for lang in ("zh", "en")]


def test_languages() -> None:
    """两版使用相同取数请求、参考文献和插图，两套插图都在仓库里。"""
    zh, en = SOURCES_TEX
    assert set(requests(zh)) == set(requests(en))
    assert {item.command for item in requests(zh)} == {"val", "pct", "ci", "cipct"}
    cited, figures = [], []
    bib = (PAPER / "references.bib").read_text()
    for source, lang in zip(SOURCES_TEX, ("zh", "en"), strict=True):
        body = re.sub(r"(?<!\\)%[^\n]*", "", source.read_text())
        citations = re.findall(r"\\cite[pt]?\*?(?:\[[^\]]*\])*\{([^}]+)\}", body)
        names = {key.strip() for group in citations for key in group.split(",")}
        assert names and names <= set(re.findall(r"@\w+\{([^,]+),", bib))
        cited.append(names)
        files = set(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", body))
        assert len(files) == 5
        for file in files:
            pdf = (PAPER / "figures" / lang / file).read_bytes()
            assert (
                pdf.startswith(b"%PDF")
                and b"/CreationDate" not in pdf
                and b"/ModDate" not in pdf
            )
        figures.append(files)
    assert cited[0] == cited[1]
    assert figures[0] == figures[1]


def test_numbers() -> None:
    """正文实际用到的每个数字都能从限定范围内的汇总重新生成。"""
    saved = (PAPER / "numbers.tex").read_bytes()
    assert definitions(SOURCES_TEX).encode() == saved
    for name in ("results", "bench-results"):
        assert SOURCES[name] == Path("study") / f"{name}.json"


def test_tables() -> None:
    """表格必须列全两组各部位、全部方法和三种报告口径，不能漏掉罕见部位。"""
    data = json.loads(SOURCES["origin-network"].read_text())
    for source in SOURCES_TEX:
        text = source.read_text()
        assert set(re.findall(r"\\label\{tab:(\w+)\}", text)) == {
            "sites",
            "main",
            "report",
        }
        paths = {item.path for item in requests(source)}
        for group in ("pilot", "test"):
            for site in data["site_counts"][group]["sites"]:
                assert f"origin-network.site_counts.{group}.sites.{site}" in paths
        for name in data["methods"]:
            for metric in (
                "loss",
                "side_loss",
                "auc",
                "first",
                "top3",
                "left_correct",
                "right_correct",
            ):
                assert f"origin-network.methods.{name}.{metric}" in paths
        for name in data["report_counts"]:
            for metric in (
                "claim",
                "coverage",
                "size",
                "left_correct",
                "right_correct",
            ):
                assert f"origin-network.report_counts.{name}.{metric}" in paths


def test_formats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """小例锁住数学负号、两端百分号、区间连接词、中文键和跨行请求。"""
    path = tmp_path / "example.json"
    path.write_text(
        json.dumps(
            {
                "差值": {"estimate": -0.012, "ci95": [-0.034, 0.021]},
                "门槛": {"0.8": 0.87},
            }
        )
    )
    monkeypatch.setitem(SOURCES, "example", path)
    source = tmp_path / "paper.tex"
    source.write_text(
        r"% \val{不存在}{1}"
        "\n"
        r"\val{example.差值.estimate}{3}\%\pct{example.差值.estimate}{1}"
        "\n"
        r"\ci{example.差值}{3}\cipct"
        "\n"
        r"{example.差值}{1}\pct{example.门槛.0.8}{0}"
    )
    result = definitions([source])
    assert r"{\ensuremath{-0.012}}" in result
    assert r"{\ensuremath{-1.2}\%}" in result
    assert r"{\ensuremath{-0.034}\rangejoin{}\ensuremath{0.021}}" in result
    assert r"{\ensuremath{-3.4}\%\rangejoin{}\ensuremath{2.1}\%}" in result
    assert r"{\ensuremath{87}\%}" in result
    assert format_number(-0.0001, 2, False) == r"\ensuremath{0.00}"


@pytest.mark.parametrize(
    "key",
    ["unknown.foo", "origin-network.错别字", "numbers.gap", "results.primary.n.错"],
)
def test_bad_path(tmp_path: Path, key: str) -> None:
    """路径缺失或命中非数值节点时，报错指出哪一份正文的哪一行。"""
    source = tmp_path / "paper.en.tex"
    source.write_text("first\n% second\n" + rf"\val{{{key}}}{{2}}")
    with pytest.raises(ValueError, match=rf"paper\.en\.tex:3 .*{re.escape(key)}"):
        definitions([source])
