"""在断网浏览器中核对两个页面的部位表、区间、候选标记和可读性。"""

import json
import os
from pathlib import Path
from typing import Literal

import pytest
from playwright.sync_api import Page
from typer.testing import CliRunner

from percuss.cli import app
from percuss.viewer.output import html

pytestmark = pytest.mark.browser
DATA = json.loads(
    (
        Path(__file__).resolve().parents[1] / "src/percuss/viewer" / "pairs.json"
    ).read_text()
)
EXPLORE = Path(__file__).resolve().parents[1] / "src/percuss/viewer" / "explore.html"
NAMES = [
    "左冠窦",
    "主动脉瓣与二尖瓣连接处",
    "肺动脉瓣前窦",
    "肺动脉瓣左窦",
    "肺动脉瓣右窦",
    "右室流出道前间隔",
    "右室流出道后间隔",
    "右室流出道游离壁",
]


def rate(value: float) -> str:
    """页面的百分数都四舍五入到整数。"""
    return f"{int(value * 100 + 0.5)}%"


@pytest.fixture(scope="module")
def simulated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """使用随包模拟记录建立测试用报告，保留单独的 JSON 作核对。"""
    target = tmp_path_factory.mktemp("pairs") / "simulated.html"
    result = CliRunner().invoke(
        app,
        [
            "locate",
            str(
                Path(__file__).resolve().parents[1]
                / "src/percuss/viewer"
                / "simulated-outflow.csv"
            ),
            "--out",
            str(target),
        ],
    )
    assert result.exit_code == 0
    return target


def test_pairs_grid(page: Page) -> None:
    """逐格核对默认值、区间、下三角顺序和切换后的模拟数值。"""
    page.goto(EXPLORE.as_uri())
    assert page.locator("#totals + #pairs").is_visible()
    assert page.locator("#pairs h2").inner_text().startswith("图 2　哪些部位分得开")
    assert not page.locator("#pair-candidates").is_visible()
    assert page.locator("#pair-groups + .pair-tools").is_visible()
    assert page.locator("#pair-groups tbody tr").evaluate_all(
        "rs=>rs.map(r=>[...r.cells].map(c=>c.innerText))"
    ) == [
        [g["name"], str(g["count"]), rate(g["simulated"]), rate(g["real"])]
        for g in DATA["groups"]
    ]
    for phrase in [
        "100% 表示总能分开",
        "50% 等于猜",
        "右冠窦 5 人",
        "左右冠窦交界 3 人",
        "左室顶部 3 人",
        "不足 10 人",
        "真人检验后才定",
        "没有按比较次数收紧",
        "不是对某个人的判断",
        "区间下端高于 50% 才上色",
    ]:
        assert phrase in page.locator("#pairs").inner_text()
    sites = DATA["sites"]
    table = page.locator("#pair-grid")
    assert table.locator("thead th").all_text_contents()[1:] == list(
        map(str, range(1, 9))
    )
    assert table.locator("tbody th").all_text_contents() == [
        f"{i} {name}" for i, name in enumerate(NAMES, 1)
    ]
    assert table.locator("tbody tr").evaluate_all(
        "rs=>rs.map(r=>r.querySelectorAll('button').length)"
    ) == list(range(8))
    ordered = sorted(
        DATA["pairs"], key=lambda r: (sites.index(r["b"]), sites.index(r["a"]))
    )
    buttons = table.locator("button")
    modes = page.locator(".pair-tools button")
    assert modes.all_inner_texts() == ["真人检验", "模拟"]
    for key in ["real", "simulated", "real"]:
        if key == "simulated":
            modes.last.press("Enter")
        elif modes.last.get_attribute("aria-pressed") == "true":
            modes.first.click()
        assert buttons.all_text_contents() == [rate(r[key]) for r in ordered]
        backgrounds = buttons.evaluate_all(
            "bs=>bs.map(b=>getComputedStyle(b).backgroundColor)"
        )
        for bg, row in zip(backgrounds, ordered, strict=True):
            assert (bg == "rgb(255, 255, 255)") == (key == "real" and row["low"] <= 0.5)
        source = "真人检验" if key == "real" else "模拟"
        assert buttons.evaluate_all(
            "bs=>bs.map(b=>b.getAttribute('aria-label').split('，')[1])"
        ) == [f"{source} {rate(r[key])}" for r in ordered]
    for i, r in enumerate(ordered):
        buttons.nth(i).focus()
        text = page.locator("#pair-detail").inner_text()
        for site in ("a", "b"):
            assert NAMES[sites.index(r[site])] in text
        assert (
            f"真人检验为 {rate(r['real'])}，95% 区间为 {rate(r['low'])} 至 {rate(r['high'])}"
            in text
        )
        assert f"模拟为 {rate(r['simulated'])}" in text
        assert ("看得出能分开" if r["low"] > 0.5 else "没有看出能分开") in text


def test_pairs_keyboard(page: Page, tmp_path: Path) -> None:
    """没有 WebGL 时仍可点击或用方向键浏览，区间下端恰好五成时不作肯定判断。"""
    page.add_init_script("HTMLCanvasElement.prototype.getContext=()=>null")
    path = tmp_path / "boundary.html"
    body = EXPLORE.read_text()
    raw = body.split('id="pair-data">')[1].split("</script>")[0]
    table = json.loads(raw)
    table["pairs"][0]["low"] = 0.5
    table["pairs"][1].update(real=0.4, low=0.3, high=0.48)
    path.write_text(body.replace(raw, json.dumps(table)))
    page.goto(path.as_uri())
    assert "WebGL" in page.locator("#heart").inner_text()
    cells = page.locator("#pair-grid button")
    cells.first.click()
    assert "50% 至" in page.locator("#pair-detail").inner_text()
    assert "没有看出能分开" in page.locator("#pair-detail").inner_text()
    assert (
        cells.first.evaluate("b=>getComputedStyle(b).backgroundColor")
        == "rgb(255, 255, 255)"
    )
    cells.nth(1).click()
    assert "30% 至 48%，没有看出能分开" in page.locator("#pair-detail").inner_text()
    assert (
        cells.nth(1).evaluate("b=>getComputedStyle(b).backgroundColor")
        == "rgb(255, 255, 255)"
    )
    cells.first.focus()
    for key, idx in [
        ("ArrowDown", 1),
        ("ArrowRight", 2),
        ("ArrowLeft", 1),
        ("ArrowUp", 0),
    ]:
        page.keyboard.press(key)
        assert cells.nth(idx).evaluate(
            "b=>b===document.activeElement && b.getAttribute('aria-pressed')==='true'"
        )
    cells.last.click()
    assert "右室流出道游离壁" in page.locator("#pair-detail").inner_text()


def test_pairs_candidates(page: Page, simulated: Path, tmp_path: Path) -> None:
    """不下结论时仍按名单内的可比部位计数，人数不足的只做标记。"""
    data = json.loads(simulated.with_suffix(".json").read_text())
    data.update(left=0.49, abstain="左右两侧的概率都低于八成")
    for row in data["sites"]:
        row["candidate"] = row["name"] in {"LCC", "AC", "LC", "RCC"}
    path = tmp_path / "abstain.html"
    path.write_text(html(json.dumps(data, ensure_ascii=False)))
    page.add_init_script("HTMLCanvasElement.prototype.getContext=()=>null")
    page.goto(path.as_uri())
    assert page.locator("#view-only").is_visible()
    assert page.locator("#locations + #similar + #pairs").is_visible()
    assert page.locator("#pair-grid tbody .listed").all_text_contents() == [
        "1 ● 左冠窦",
        "3 ● 肺动脉瓣前窦",
        "4 ● 肺动脉瓣左窦",
    ]
    assert page.locator("#pair-grid thead .listed").all_text_contents() == [
        "1",
        "3",
        "4",
    ]
    assert "● 右冠窦 5 人" in page.locator("#pair-small").inner_text()
    report = json.loads(EXPLORE.with_name("origin-pairs.json").read_text())
    assert not page.locator("#pairs .pair-tools button").count()
    assert "模拟" not in page.locator("#pairs").inner_text()
    assert "五次交叉验证" in page.locator("#pairs").inner_text()
    assert "同一外折" in page.locator("#pairs").inner_text()
    assert page.locator("#pair-groups tbody tr").evaluate_all(
        "rs=>rs.map(r=>[...r.cells].map(c=>c.innerText))"
    ) == [[g["name"], str(g["count"]), rate(g["real"])] for g in report["groups"]]
    sites = report["sites"]
    ordered = sorted(
        report["pairs"], key=lambda r: (sites.index(r["b"]), sites.index(r["a"]))
    )
    buttons = page.locator("#pair-grid button")
    assert buttons.all_text_contents() == [rate(r["real"]) for r in ordered]
    assert buttons.evaluate_all(
        "bs=>bs.map(b=>getComputedStyle(b).backgroundColor==='rgb(255, 255, 255)')"
    ) == [r["low"] <= 0.5 for r in ordered]
    uncertain = sum(
        r["low"] <= 0.5 for r in ordered if {r["a"], r["b"]} <= {"LCC", "AC", "LC"}
    )
    assert (
        f"有 3 对做过真人比较，其中 {uncertain} 对没有看出能分开"
        in page.locator("#pair-candidates").inner_text()
    )
    for i, r in enumerate(ordered):
        buttons.nth(i).focus()
        assert (
            f"交叉验证为 {rate(r['real'])}，95% 区间为 {rate(r['low'])} 至 {rate(r['high'])}"
            in page.locator("#pair-detail").inner_text()
        )
    assert "不是对某个人的判断" in page.locator("#pairs").inner_text()


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("width", [1280, 390])
@pytest.mark.parametrize("name", ["explore", "report"])
def test_pairs_layout(
    page: Page, simulated: Path, theme: Literal["light", "dark"], width: int, name: str
) -> None:
    """两页在明暗两种主题下都不能溢出，逐格核对文字与背景的对比度。"""
    page.set_viewport_size({"width": width, "height": 844})
    page.emulate_media(color_scheme=theme)
    page.goto((EXPLORE if name == "explore" else simulated).as_uri())
    assert page.evaluate("document.documentElement.scrollWidth===innerWidth")
    section = page.locator("#pairs")
    assert section.locator("button,th,td").evaluate_all(
        "items=>items.every(e=>e.scrollWidth<=e.clientWidth+1)"
    )
    contrasts = section.locator("#pair-grid button,.pair-tools button").evaluate_all("""
    buttons=>buttons.map(b=>{
      const c=getComputedStyle(b);
      function light(rgb){
        const [r,g,v]=rgb.match(/\\d+/g).map(x=>x/255).map(x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4);
        return .2126*r+.7152*g+.0722*v;
      }
      const a=light(c.color),z=light(c.backgroundColor);
      return (Math.max(a,z)+.05)/(Math.min(a,z)+.05)
    })""")
    assert len(contrasts) == (30 if name == "explore" else 28) and min(contrasts) >= 4.5
    if directory := os.getenv("PERCUSS_PAIRS_SCREENSHOTS"):
        section.screenshot(path=Path(directory) / f"{name}-{theme}-{width}.png")
