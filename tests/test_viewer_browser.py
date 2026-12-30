"""用隔离的 Chromium 断网打开报告。所有变体都从随包模拟记录生成。"""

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
EXAMPLE = Path("src/percuss/viewer/simulated-outflow.csv").resolve()


@pytest.fixture(scope="module")
def example(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """调用命令生成网页和 JSON，文件名含引号，检查文件路径不参与代码生成。"""
    target = tmp_path_factory.mktemp("reports") / '报告 "<模拟>&.html'
    result = CliRunner().invoke(app, ["locate", str(EXAMPLE), "--out", str(target)])
    assert result.exit_code == 0
    return target


def drawing(page: Page, selector: str) -> str:
    """直接比较画布像素，避免只改文字或部位编号时误判为已重绘。"""
    return page.locator(selector + " canvas").evaluate("canvas => canvas.toDataURL()")


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("width", [1280, 390])
def test_report_layout(
    page: Page, example: Path, theme: Literal["light", "dark"], width: int
) -> None:
    """检查四种尺寸与配色下的文字、顺序、十二导联、离线资源和列布局。"""
    page.set_viewport_size({"width": width, "height": 844})
    page.emulate_media(color_scheme=theme)
    page.goto(example.as_uri())
    page.wait_for_selector("#map canvas")
    assert page.evaluate("document.documentElement.scrollWidth===innerWidth")
    assert (
        page.evaluate("getComputedStyle(document.documentElement).backgroundColor")
        == "rgb(255, 255, 255)"
    )
    assert page.locator("#simulated").is_visible()
    assert page.locator("#decision").inner_text() == "模型判断起点更可能在右侧。"
    assert page.locator("#model-left").inner_text() == "<0.1%"
    assert page.locator("#rule-left").inner_text() == "11.3%"
    body = page.locator("main").inner_text()
    assert (
        body.index("左右判断")
        < body.index("图 1")
        < body.index("图 2")
        < body.index("图 3")
        < body.index("图 4")
        < body.index("适用范围")
    )
    warning = "左侧概率按左侧约占两成的病人校准，左侧更常见的人群可能不准。"
    assert warning in page.locator("footer").inner_text() and body.count(warning) == 1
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
    assert page.locator("#traces polyline").count() == 24
    assert page.locator("#overlay polyline").count() == 24
    assert page.locator("#matches button").count() == 5
    assert page.locator("#sites button").count() == 11
    assert "percuss locate RECORD.csv --fs 2000 --beat 编号 --out report.html" in (
        page.locator("#command").text_content() or ""
    )
    assert page.locator("#hashes dd").count() == 7
    assert not page.locator("#simulation,#spread,#time").count()
    assert page.locator("#map").evaluate(
        "e=>e.getBoundingClientRect().right<=document.querySelector('#sites').getBoundingClientRect().left"
    ) == (width == 1280)
    if width == 390:
        assert page.evaluate(
            "document.querySelector('#map').getBoundingClientRect().bottom <= "
            "document.querySelector('#sites').getBoundingClientRect().top"
        )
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
        data["record"]["warnings"].append("真人检验没有包含人工改选的情况。")
    if case == "no_webgl":
        page.add_init_script("HTMLCanvasElement.prototype.getContext=()=>null")
    injected = '</script><script>window.injected=1</script>"&\u2028\u2029'
    data["record"]["warnings"].append(injected)
    file = tmp_path / "variant.html"
    file.write_text(html(json.dumps(data, ensure_ascii=False)))
    page.goto(file.as_uri())
    assert not page.evaluate("window.injected")
    assert injected in (page.locator("#warnings").text_content() or "")
    assert page.locator("#sites button").count() == 11
    assert page.locator("#traces .pvc").count() == 12
    decision = page.locator("#decision").inner_text()
    if case == "abstain":
        assert (
            decision.startswith("不下结论")
            and data["abstain"] in decision
            and "更可能" not in decision
        )
        assert page.locator("#model-left").inner_text() == "49.0%"
        assert "57 人，判对 42 人" in page.locator("#direction").inner_text()
        assert "177 人" not in page.locator("#direction").inner_text()
        caution = page.locator("#locations > p").first
        assert caution.is_visible()
        assert (
            caution.inner_text()
            == "模型对这份记录不下结论，名单只供查看，不能当作判断。"
        )
    if case in ("manual", "no_sinus"):
        body = page.locator("body").inner_text()
        assert "177 人" not in body and "86%" not in body and "234 人中的" not in body
    if case == "no_sinus":
        assert "未找到正常心跳" in page.locator("#beat-title").inner_text()
        assert page.locator("#traces .sinus").count() == 0
    if case == "disagree":
        assert "方向不一致" in decision
    if case == "manual":
        assert "人工选择" in page.locator("#pvc-number").inner_text()
        assert "没有包含人工改选" in page.locator("#warnings").inner_text()
    if case == "no_webgl":
        assert page.locator("canvas").count() == 0
        assert "WebGL" in page.locator("#map").inner_text()
        assert page.locator("#traces polyline").count() == 24
        assert page.locator("#overlay polyline").count() == 24


@pytest.mark.parametrize("left", [0.2, 0.8, 0.99999, None])
def test_confidence(
    page: Page, example: Path, tmp_path: Path, left: float | None
) -> None:
    """边界两侧都算八成把握，模拟心跳差别过大时不套用真人检验正确人数。"""
    data = json.loads(example.with_suffix(".json").read_text())
    if left is None:
        data.update(left=0.98, abstain="与最接近的模拟心跳差别过大")
    else:
        data["left"] = left
    path = tmp_path / "confidence.html"
    path.write_text(html(json.dumps(data)))
    page.goto(path.as_uri())
    section = page.locator("#direction").inner_text()
    if left is None:
        assert data["abstain"] in section
        assert "真人检验" not in section and "判对" not in section
        assert "名单只供查看" in page.locator("#locations").inner_text()
    else:
        assert "177 人，判对 173 人" in section and "57 人" not in section
        assert "234 人中的 215 人" in section
        assert "概率接近 0 或 100% 也不代表确定" in section
        assert "名单只供查看" not in page.locator("#locations").inner_text()


def test_duration_display(page: Page, example: Path, tmp_path: Path) -> None:
    """小数秒只在页面四舍五入到一位。"""
    data = json.loads(example.with_suffix(".json").read_text())
    data["record"]["duration"] = 59.321
    path = tmp_path / "duration.html"
    path.write_text(html(json.dumps(data)))
    page.goto(path.as_uri())
    assert "59.3 秒" in page.locator("#metadata").inner_text()
    assert (
        page.evaluate(
            "JSON.parse(document.getElementById('report').textContent).record.duration"
        )
        == 59.321
    )


def test_match_order(page: Page, example: Path) -> None:
    """JSON 保留分块概率顺序，页面单独按相关系数降序编号并对应正确波形。"""
    page.goto(example.as_uri())
    data = json.loads(example.with_suffix(".json").read_text())
    matches = data["matches"]
    assert [round(m["correlation"], 3) for m in matches] == [
        0.927,
        0.904,
        0.886,
        0.882,
        0.894,
    ]
    ordered = sorted(matches, key=lambda m: -m["correlation"])
    assert page.locator("#matches strong").all_text_contents() == [
        f"{m['correlation']:.3f}" for m in ordered
    ]
    assert "概率最高的五个分块" in page.locator(".compare").locator("..").inner_text()
    button = page.locator("#matches button").nth(2)
    button.press("Enter")
    assert button.inner_text().startswith("3.")
    check_scale(page, "overlay", [data["leads"]["pvc"], ordered[2]["wave"]])


def check_scale(page: Page, chart_id: str, waves: list[list[list[float]]]) -> None:
    """逐个样本比较绘制位置，叠放的两组波形也须共用一个比例。"""
    chart = page.locator(f"#{chart_id}")
    mids = chart.locator("line").evaluate_all(
        "lines=>lines.filter(l=>l.y1.baseVal.value===l.y2.baseVal.value).map(l=>l.y1.baseVal.value)"
    )
    expanded = []
    for wave in waves:
        a, b, *chest = wave
        expanded.append(
            [
                a,
                b,
                [v - u for u, v in zip(a, b)],
                [-(u + v) / 2 for u, v in zip(a, b)],
                [u - v / 2 for u, v in zip(a, b)],
                [v - u / 2 for u, v in zip(a, b)],
                *chest,
            ]
        )
    peak = max(abs(v) for wave in expanded for row in wave for v in row)
    gain = 41 / peak
    height = 108
    values = chart.locator("polyline").evaluate_all(
        "lines=>lines.map(l=>Array.from(l.points,p=>p.y))"
    )
    for k, wave in enumerate(expanded):
        for row, mid, ys in zip(wave, mids, values[k :: len(waves)], strict=True):
            assert min(ys) > 0 and max(ys) < height
            assert ys == pytest.approx([mid - v * gain for v in row], abs=0.006)


def test_lead_scale(page: Page, example: Path, tmp_path: Path) -> None:
    """逐点核对导联共用的幅度比例，并检查首尾导联没有越过绘图区。"""
    data = json.loads(example.with_suffix(".json").read_text())
    data["leads"]["pvc"][0][15] = 10
    data["leads"]["pvc"][-1][15] = -10
    path = tmp_path / "peaks.html"
    path.write_text(html(json.dumps(data)))
    page.goto(path.as_uri())
    check_scale(page, "traces", [data["leads"]["pvc"], data["leads"]["sinus"]])


@pytest.mark.parametrize("width,rows", [(1280, 3), (390, 6)])
def test_twelve_leads(page: Page, example: Path, width: int, rows: int) -> None:
    """按实际坐标检查两幅图的全部十二导联及两条曲线的共同时间轴。"""
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(example.as_uri())
    for chart in ("traces", "overlay"):
        boxes = page.locator(
            f"#{chart} svg"
        ).evaluate_all("""els=>els.map(e=>{
          const r=e.getBoundingClientRect();
          return [r.x,r.y,e.querySelector('text').textContent,
                  [...e.querySelectorAll('polyline')].map(l=>Array.from(l.points,p=>p.x))]})""")
        assert len(boxes) == 12
        assert len({b[0] for b in boxes}) == 12 // rows
        assert len({b[1] for b in boxes}) == rows
        assert [b[2] for b in sorted(boxes)] == [
            "I",
            "II",
            "III",
            "aVR",
            "aVL",
            "aVF",
            "V1",
            "V2",
            "V3",
            "V4",
            "V5",
            "V6",
        ]
        for b in boxes:
            assert b[3][0] == b[3][1] == boxes[0][3][0]


def test_heart_views(page: Page, example: Path) -> None:
    """参考心脏从正面看，键盘切换和拖动后图像、方向标记同时变化。"""
    page.goto(example.as_uri())
    for selector in ("#map",):
        host = page.locator(selector)
        assert host.locator("button").all_text_contents() == [
            "正面",
            "上方",
            "左侧",
            "背面",
        ]
        front = drawing(page, selector)
        assert host.get_by_text("病人左侧", exact=True).evaluate(
            "el=>el.getBoundingClientRect().left > el.parentElement.getBoundingClientRect().left + el.parentElement.clientWidth / 2"
        )
        for view, right, top in [
            ("背面", "病人右侧", "上"),
            ("左侧", "后", "上"),
            ("上方", "病人左侧", "后"),
            ("正面", "病人左侧", "上"),
        ]:
            host.get_by_role("button", name=view).press("Enter")
            if view == "上方":
                assert host.locator("svg text:visible").all_text_contents() == [
                    "主动脉瓣",
                    "肺动脉瓣",
                    "二尖瓣",
                    "三尖瓣",
                ]
            assert host.locator(".right").inner_text() == right
            assert host.locator(".top").inner_text() == top
            assert (front == drawing(page, selector)) == (view == "正面")
        box = host.locator("canvas").bounding_box()
        assert box
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + box["height"] / 4, y, steps=3)
        page.mouse.up()
        assert host.locator(".right").inner_text() in ["前", "后"]
        assert front != drawing(page, selector)


def test_site_keyboard(page: Page, example: Path) -> None:
    """用键盘切换部位，检查名单顺序、概率点图和心脏轮廓更新。"""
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
    assert page.locator("#sites [data-candidate=true]").count() == sum(
        site["candidate"] for site in data["sites"]
    )
    initial = drawing(page, "#map")
    choice = page.locator("#sites button").first
    choice.press("Enter")
    assert choice.get_attribute("aria-pressed") == "true"
    assert choice.evaluate("b=>getComputedStyle(b).outlineStyle") == "solid"
    assert "右室流出道游离壁" in page.locator("#selection").inner_text()
    assert "39.5%" in page.locator("#selection").inner_text()
    assert initial != drawing(page, "#map")
    assert page.locator("#sites .track i").count() == 11
    trace = page.locator("#overlay .sinus").first
    points = trace.get_attribute("points")
    page.locator("#matches button").nth(1).press("Space")
    assert trace.get_attribute("points") != points
