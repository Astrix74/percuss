"""用隔离的 Chromium 断网打开报告。所有变体都从随包模拟记录生成。"""

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import pytest
from playwright.sync_api import Browser, Page, expect, sync_playwright
from typer.testing import CliRunner

from percuss.cli import app
from percuss.viewer import html

pytestmark = pytest.mark.browser
EXAMPLE = Path("src/percuss/viewer/simulated-outflow.csv").resolve()


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    """在无外网的页面使用软件 WebGL，不需要工作站配备显卡。"""
    with sync_playwright() as engine:
        instance = engine.chromium.launch(
            channel=os.getenv("PERCUSS_BROWSER"),
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        yield instance
        instance.close()


@pytest.fixture(scope="module")
def example(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """调用命令生成网页和 JSON，文件名含引号，检查文件路径不参与代码生成。"""
    target = tmp_path_factory.mktemp("reports") / '报告 "<模拟>&.html'
    result = CliRunner().invoke(app, ["locate", str(EXAMPLE), "--out", str(target)])
    assert result.exit_code == 0
    return target


@pytest.fixture
def page(browser: Browser) -> Iterator[Page]:
    """每份报告只允许加载本地文档，网络尝试、脚本异常和控制台错误都使测试失败。"""
    current = browser.new_page(offline=True, viewport={"width": 1280, "height": 844})
    errors = []
    current.on("pageerror", lambda error: errors.append(str(error)))
    current.on(
        "console",
        lambda message: (
            errors.append(message.text) if message.type == "error" else None
        ),
    )
    current.on(
        "request",
        lambda request: (
            errors.append(request.url)
            if request.resource_type != "document"
            or not request.url.startswith("file:")
            else None
        ),
    )
    yield current
    current.close()
    assert not errors


def drawing(page: Page, selector: str) -> str:
    """直接比较画布像素，避免只改文字或部位编号时误判为已重绘。"""
    return page.locator(selector + " canvas").evaluate("canvas => canvas.toDataURL()")


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("width", [1280, 390])
def test_report_layout(
    page: Page, example: Path, theme: Literal["light", "dark"], width: int
) -> None:
    """检查四种尺寸与配色下的文字、顺序、八导联、离线资源和列布局。"""
    page.set_viewport_size({"width": width, "height": 844})
    page.emulate_media(color_scheme=theme)
    page.goto(example.as_uri())
    page.wait_for_selector("#spread canvas")
    assert page.evaluate("document.documentElement.scrollWidth===innerWidth")
    assert page.evaluate(
        "getComputedStyle(document.documentElement).backgroundColor"
    ) == ("rgb(255, 255, 255)" if theme == "light" else "rgb(17, 27, 34)")
    assert page.locator("#simulated").is_visible()
    assert page.locator("#decision").inner_text() == "模型判断起点更可能在右侧。"
    assert page.locator("#model-left").inner_text() == "<0.1%"
    assert page.locator("#rule-left").inner_text() == "11.3%"
    body = page.locator("main").inner_text()
    assert (
        body.index("左右判断")
        < body.index("选中的心跳")
        < body.index("候选部位")
        < body.index("激动过程")
    )
    for value in (
        "不能用于诊断",
        "234 人中的 215 人",
        "202 人",
        "86%",
        "5.0 个",
        "一家医院",
        "结构性心脏病",
        "起搏器",
        "CC BY 4.0",
        "不能从图中读出毫伏值",
    ):
        assert value in body
    assert "48 个分块" not in body
    assert "21.2%" in page.locator("#outside").inner_text()
    assert "未经检验" in page.locator("#outside").inner_text()
    assert page.locator("#groups tr").count() == 2
    assert (
        page.locator("#pvc-chart polyline").count()
        == page.locator("#sinus-chart polyline").count()
        == 8
    )
    assert page.locator("#overlay polyline").count() == 16
    assert page.locator("#matches button").count() == 5
    assert page.locator("#sites button").count() == 15
    assert "percuss locate RECORD.csv --fs 2000 --beat 编号 --out report.html" in (
        page.locator("#command").text_content() or ""
    )
    assert page.locator("#hashes dd").count() == 7
    assert page.locator("#time").input_value() == "0"
    assert page.locator("#beats").evaluate(
        "e=>getComputedStyle(e).gridTemplateColumns.split(' ').length"
    ) == (1 if width == 390 else 2)
    if directory := os.getenv("PERCUSS_SCREENSHOTS"):
        page.screenshot(path=Path(directory) / f"{theme}-{width}.png", full_page=True)


@pytest.mark.parametrize(
    "case", ["abstain", "no_sinus", "disagree", "manual", "no_webgl"]
)
def test_report_variants(page: Page, example: Path, tmp_path: Path, case: str) -> None:
    """把不确定性、缺拍和改选明确展示。无 WebGL 时保留全部文字和波形。"""
    data = json.loads(example.with_suffix(".json").read_text())
    if case == "abstain":
        data.update(left=0.49, abstain="左右两侧的概率都低于八成")
    if case == "no_sinus":
        data["leads"]["sinus"] = None
        data["record"]["sinus"] = None
    if case == "disagree":
        data["v2"]["left"] = 0.72
    if case == "manual":
        data["record"]["manual"] = True
        data["record"]["warnings"].append("终考没有检验人工改选的结果。")
    if case == "no_webgl":
        page.add_init_script("HTMLCanvasElement.prototype.getContext=()=>null")
    injected = '</script><script>window.injected=1</script>"&\u2028\u2029'
    data["record"]["warnings"].append(injected)
    file = tmp_path / "variant.html"
    file.write_text(html(json.dumps(data, ensure_ascii=False)))
    page.goto(file.as_uri())
    assert not page.evaluate("window.injected")
    assert injected in (page.locator("#warnings").text_content() or "")
    assert page.locator("#sites button").count() == 15
    assert page.locator("#pvc-chart polyline").count() == 8
    decision = page.locator("#decision").inner_text()
    if case == "abstain":
        assert (
            decision.startswith("不下结论")
            and data["abstain"] in decision
            and "更可能" not in decision
        )
        assert page.locator("#model-left").inner_text() == "49.0%"
    if case == "no_sinus":
        assert "未找到正常心跳" in page.locator("#sinus-chart").inner_text()
        assert page.locator("#sinus-chart svg").count() == 0
    if case == "disagree":
        assert "方向不一致" in decision
    if case == "manual":
        assert "人工选择" in page.locator("#pvc-number").inner_text()
        assert "没有检验人工改选" in page.locator("#warnings").inner_text()
    if case == "no_webgl":
        assert page.locator("canvas").count() == 0
        for target in ("#map", "#spread"):
            assert "WebGL" in page.locator(target).inner_text()
        assert page.locator("#timeline polyline").count() == 8
        assert page.locator("#overlay polyline").count() == 16


def test_site_keyboard(page: Page, example: Path) -> None:
    """用键盘切换部位，检查名单顺序、两幅心脏图和模拟波形同时更新。"""
    page.goto(example.as_uri())
    data = json.loads(example.with_suffix(".json").read_text())
    labels = page.locator("#sites button small").all_text_contents()
    assert [s.strip() for s in labels[:11]] == [
        s["name"]
        for s in sorted(
            (s for s in data["sites"] if s["conditional"] is not None),
            key=lambda s: -s["conditional"],
        )
    ]
    boundary = 2 + sum(site["candidate"] for site in data["sites"])
    assert (
        page.locator(f"#sites h3:nth-child({boundary})")
        .inner_text()
        .startswith("未列入名单")
    )
    initial = drawing(page, "#map")
    previous = drawing(page, "#spread")
    wave = page.locator("#timeline polyline").first.get_attribute("points")
    choice = page.locator("#sites button").first
    choice.press("Enter")
    assert choice.get_attribute("aria-pressed") == "true"
    assert choice.evaluate("b=>getComputedStyle(b).outlineStyle") == "solid"
    assert page.locator("#origin").input_value() == "FreeWall"
    assert "右室流出道游离壁" in page.locator("#selection").inner_text()
    assert "39.5%" in page.locator("#selection").inner_text()
    assert "整体概率 31.1%" in page.locator("#selection").inner_text()
    assert initial != drawing(page, "#map") and previous != drawing(page, "#spread")
    assert wave != page.locator("#timeline polyline").first.get_attribute("points")
    page.locator("#origin").select_option("NCC")
    assert "无冠窦" in page.locator('#sites [aria-pressed="true"]').inner_text()
    trace = page.locator("#overlay .sinus").first
    points = trace.get_attribute("points")
    page.locator("#matches button").nth(1).press("Space")
    assert trace.get_attribute("points") != points


def test_activation_clock(page: Page, example: Path) -> None:
    """减少动画时不自动播放。按键和拖动后，心肌与心电图使用同一时刻。"""
    page.emulate_media(reduced_motion="reduce")
    page.goto(example.as_uri())
    assert (
        "这是平均心脏的模拟过程，不是这位病人的心脏"
        in page.locator("#simulation").inner_text()
    )
    slider = page.locator("#time")
    play = page.locator("#play")
    start = drawing(page, "#spread")
    assert slider.input_value() == "0" and play.inner_text() == "播放"
    play.press("Enter")
    expect(slider).not_to_have_value("0")
    play.press("Space")
    assert play.inner_text() == "播放"
    slider.press("Home")
    slider.press("ArrowRight")
    assert slider.input_value() == "1"
    box = slider.bounding_box()
    assert box
    page.mouse.move(box["x"] + 7, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.mouse.move(
        box["x"] + box["width"] * 0.4, box["y"] + box["height"] / 2, steps=3
    )
    page.mouse.up()
    ms = int(slider.input_value())
    assert 70 < ms < 110 and page.locator("#clock").inner_text() == f"{ms} ms"
    assert start != drawing(page, "#spread")
    cursor = float(page.locator("#timeline .cursor").get_attribute("x1") or "-1")
    first, last = page.locator("#timeline polyline").first.evaluate(
        "p=>[p.points[0].x,p.points[p.points.length-1].x]"
    )
    assert (cursor - first) / (last - first) == pytest.approx(
        ms / int(slider.get_attribute("max") or 1), abs=0.0001
    )
    slider.press("Home")
    assert start == drawing(page, "#spread")
