"""在断网浏览器中用模拟数据检查选点、对照、模型答案和教学示例。"""

import os
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from playwright.sync_api import Page, expect

pytestmark = pytest.mark.browser
PAGE = Path("src/percuss/viewer/explore.html").resolve().as_uri()


def screenshot(page: Page, name: str) -> None:
    """仅在指定目录时保留完整的模拟页面。"""
    if folder := os.getenv("PERCUSS_EXPLORE_SCREENSHOTS"):
        page.screenshot(path=Path(folder) / f"{name}.png", full_page=True)


def drawing(page: Page) -> str:
    """读取正在显示的心脏像素，核对动作确实改变画面。"""
    return page.locator("#heart canvas").evaluate("el=>el.toDataURL()")


def test_explore_pick(page: Page) -> None:
    """正面中央和右下方有已知最近点，核对分层、触屏、拖动和键盘选择。"""
    page.set_viewport_size({"width": 1280, "height": 1100})
    page.goto(PAGE)
    origin = page.locator("#origin")
    assert origin.locator("optgroup").count() == 15
    assert origin.locator("option").evaluate_all(
        "opts=>opts.map(o=>Number(o.value))"
    ) == list(range(192))
    canvas = page.locator("canvas")
    box = canvas.bounding_box()
    assert box
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.click(x, y)
    assert origin.input_value() == "157"
    page.get_by_role("button", name="从里面选").press("Space")
    page.touchscreen.tap(x, y)
    assert origin.input_value() == "83"
    page.touchscreen.tap(x + 48, y + 30)
    assert origin.input_value() == "160"
    before = drawing(page)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 80, y + 10, steps=4)
    page.mouse.up()
    assert origin.input_value() == "160" and drawing(page) != before
    page.get_by_role("button", name="背面").press("Enter")
    assert page.locator("#heart .right").inner_text() == "病人右侧"
    origin.press("Home")
    assert origin.input_value() == "0"
    origin.press("ArrowDown")
    assert origin.input_value() == "1"
    origin.press("End")
    assert origin.input_value() == "191"


def test_explore_clock(page: Page) -> None:
    """播放、暂停和按键定位后，核对游标、毫秒读数和心肌颜色。"""
    page.emulate_media(reduced_motion="reduce")
    page.goto(PAGE)
    start = drawing(page)
    slider = page.locator("#time")
    play = page.locator("#play")
    assert slider.input_value() == "0"
    play.press("Enter")
    expect(slider).not_to_have_value("0")
    play.press("Space")
    assert play.inner_text() == "播放"
    slider.press("Home")
    slider.press("PageUp")
    t = int(slider.input_value())
    assert t > 0 and page.locator("#clock").inner_text() == f"{t} ms"
    first, last = page.locator("#timeline polyline").first.evaluate(
        "p=>[p.points[0].x,p.points[p.points.length-1].x]"
    )
    cursor = float(page.locator(".cursor").get_attribute("x1") or "-1")
    assert (cursor - first) / (last - first) == pytest.approx(
        t / int(slider.get_attribute("max") or 1)
    )
    assert start != drawing(page)
    slider.press("Home")
    assert start == drawing(page)


def test_explore_pair(page: Page) -> None:
    """固定一个起点再换点，显示两份波形和距离、相关系数，解除后恢复。"""
    page.goto(PAGE)
    origin = page.locator("#origin")
    origin.select_option("176")
    page.locator("#pin").press("Enter")
    origin.select_option("120")
    assert page.locator("#timeline polyline").count() == 24
    note = page.locator("#comparison").inner_text()
    assert "177 号" in note and "80.3 毫米" in note and "-0.765" in note
    page.locator("#pin").press("Space")
    assert page.locator("#timeline polyline").count() == 12


def test_explore_conditions(page: Page, exploration: dict) -> None:
    """保持起点，换条件后逐点核对实线和典型虚线，包括补出的四条肢体导联。"""
    page.goto(PAGE)
    page.locator("#origin").select_option("55")
    chart = page.locator("#timeline")
    for i in [1, 2, 3, 4]:
        page.locator("#worlds button").nth(i).press("Enter")
        assert page.locator("#origin").input_value() == "55"
        assert "典型条件" in page.locator("#secondary").inner_text()
        waves = []
        for k in [i, 0]:
            a, b, *chest = exploration["worlds"][k]["waves"][55].astype(float)
            waves.append(
                np.stack([a, b, b - a, -(a + b) / 2, a - b / 2, b - a / 2, *chest])
            )
        mid = np.array(
            chart.locator("line").evaluate_all(
                "ls=>ls.filter(l=>l.y1.baseVal.value===l.y2.baseVal.value).map(l=>l.y1.baseVal.value)"
            )
        )
        assert mid.size == 12
        gain = 0.85 * 41 / max(np.abs(w).max() for w in waves)
        bounds = np.concatenate([mid[:, None] - gain * w for w in waves], axis=1)
        assert np.min(bounds[1:].min(axis=1) - bounds[:-1].max(axis=1)) > 5.9
        for wave, css in zip(waves, [".pvc", ".sinus"], strict=True):
            actual = chart.locator(css).evaluate_all(
                "ls=>ls.map(l=>Array.from(l.points,p=>p.y))"
            )
            np.testing.assert_allclose(
                actual, mid[:, None] - gain * wave, atol=0.006, rtol=0
            )


def test_explore_answer(page: Page, exploration: dict) -> None:
    """抽查高把握判错、拒绝判断、名单命中和未评分部位。"""
    page.goto(PAGE)
    selector = page.locator("#origin")
    selector.select_option("9")
    assert "左侧" in page.locator("#truth").inner_text()
    assert "18.5%" in page.locator("#probability").inner_text()
    assert "把握不低于八成，却判错了左右" in page.locator("#verdict").inner_text()
    answers = exploration["worlds"][0]["answers"]
    assert all(
        site in page.locator("#candidates").inner_text() for site in answers[9]["list"]
    )
    i = next(i for i, a in enumerate(answers) if a["reason"])
    selector.select_option(str(i))
    verdict = page.locator("#verdict").inner_text()
    assert "不下结论" in verdict and answers[i]["reason"] in verdict
    selector.select_option("55")
    assert "名单包含真实部位" in page.locator("#coverage").inner_text()
    selector.select_option("120")
    assert "不计入覆盖率" in page.locator("#coverage").inner_text()


def test_explore_guides(page: Page, exploration: dict) -> None:
    """核对五种汇总和三个自动示例的计数、选点、条件、对照和说明。"""
    page.goto(PAGE)
    for i, w in enumerate(exploration["worlds"]):
        s = w["summary"]
        assert page.locator("#summary tr").nth(i).locator("td").all_text_contents()[
            1:
        ] == [f"{s['correct']}/192", str(s["errors"]), f"{s['covered']}/{s['total']}"]
    for i, g in enumerate(exploration["guides"]):
        card = page.locator("#guides article").nth(i)
        assert f"{g['count']} " in card.inner_text()
        card.locator("button").press("Enter")
        assert page.locator("#origin").input_value() == str(g["source"])
        assert (
            page.locator("#worlds button").nth(g["world"]).get_attribute("aria-pressed")
            == "true"
        )
        lesson = page.locator("#lesson").inner_text()
        if i < 2:
            assert f"{g['other'] + 1} 号" in lesson
            assert ["-0.765", "0.973"][i] in lesson
        else:
            assert "判错的有 0 个" in card.inner_text()
            assert "当时的名单包含真实部位" in lesson and "名单未包含真实部位" in lesson
            assert "左右判对了" in lesson
        screenshot(page, f"example-{i + 1}")


def test_explore_scope(page: Page) -> None:
    """训练重叠、模拟局限和真人终考数字均应在断网页面清楚可见。"""
    page.goto(PAGE)
    top = page.locator("header").inner_text()
    assert "平均心脏的模拟" in top and "不能用于诊断" in top
    totals = page.locator("#totals").inner_text()
    for phrase in ["4500", "168 次", "平均躯干也参加过训练", "11 个部位", "76 个起点"]:
        assert phrase in totals
    footer = page.locator("footer").inner_text()
    for phrase in ["234 人中的 215 人", "只看 V2", "86%", "5.0 个", "CC BY 4.0"]:
        assert phrase in footer


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("width", [1280, 390])
def test_explore_layout(
    page: Page, theme: Literal["light", "dark"], width: int
) -> None:
    """两种宽度和主题均无横向滚动，加载后保持暂停。"""
    page.set_viewport_size({"width": width, "height": 900})
    page.emulate_media(color_scheme=theme)
    page.goto(PAGE)
    assert page.evaluate("document.documentElement.scrollWidth===innerWidth")
    assert page.evaluate(
        "getComputedStyle(document.documentElement).backgroundColor"
    ) == ("rgb(255, 255, 255)" if theme == "light" else "rgb(17, 27, 34)")
    assert page.locator(".stage").evaluate(
        "e=>getComputedStyle(e).gridTemplateColumns.split(' ').length"
    ) == (1 if width == 390 else 2)
    assert (
        page.locator("#play").inner_text() == "播放"
        and page.locator("#time").input_value() == "0"
    )
    assert page.locator("canvas").is_visible()
    screenshot(page, f"{theme}-{width}")


def test_explore_no_webgl(page: Page) -> None:
    """关闭绘图上下文后，键盘仍能更换起点、波形和模型答案。"""
    page.add_init_script("HTMLCanvasElement.prototype.getContext=()=>null")
    page.goto(PAGE)
    assert "WebGL" in page.locator("#heart").inner_text()
    line = page.locator("#timeline polyline").first
    points = line.get_attribute("points")
    answer = page.locator("#probability").inner_text()
    page.locator("#origin").press("Home")
    assert (
        line.get_attribute("points") != points
        and page.locator("#probability").inner_text() != answer
    )
    assert page.locator("#timeline polyline").count() == 12
