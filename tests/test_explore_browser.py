"""在断网浏览器中用模拟数据检查选点、对照、模型答案和教学示例。"""

import json
import os
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from playwright.sync_api import Page, expect

pytestmark = pytest.mark.browser
PAGE = Path("src/percuss/viewer/explore.html").resolve().as_uri()


def screenshot(page: Page, name: str, full: bool = True) -> None:
    """仅在指定目录时保留模拟页面或当前视口。"""
    if folder := os.getenv("PERCUSS_EXPLORE_SCREENSHOTS"):
        page.screenshot(path=Path(folder) / f"{name}.png", full_page=full)


def drawing(page: Page) -> str:
    """读取正在显示的心脏像素，核对动作确实改变画面。"""
    return page.locator("#heart canvas").evaluate("el=>el.toDataURL()")


def nearest(exploration: dict, dx: float, dz: float, inner: bool) -> str:
    """独立用正面投影和重心坐标求前表面交点。去掉血管后按心室包围盒取景。"""
    mesh = json.loads(Path("viewer/reference.json").read_text())
    points = np.array(mesh["positions"])
    center = (points.min(0) + points.max(0)) / 2
    triangles = points[np.array(mesh["triangles"]).reshape(-1, 3)]
    system = np.ones((len(triangles), 3, 3))
    system[:, :2] = triangles[:, :, [0, 2]].transpose(0, 2, 1)
    weights = np.linalg.solve(system, np.array([center[0] + dx, center[2] + dz, 1]))
    visible = weights.min(1) >= 0
    hits = np.einsum("ti,tij->tj", weights[visible], triangles[visible])
    point = hits[hits[:, 1].argmin()]
    distances = [
        np.linalg.norm(point - o["origin"]) if o["inner"] == inner else np.inf
        for o in exploration["origins"]
    ]
    return str(np.argmin(distances))


def test_explore_pick(page: Page, exploration: dict) -> None:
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
    assert origin.input_value() == nearest(exploration, 0, 0, False)
    page.get_by_role("button", name="从里面选").press("Space")
    page.touchscreen.tap(x, y)
    assert origin.input_value() == nearest(exploration, 0, 0, True)
    dx, dz = 24, -18
    scale = min(box["width"], box["height"]) / 156
    page.touchscreen.tap(x + dx * scale, y - dz * scale)
    assert origin.input_value() == nearest(exploration, dx, dz, True)
    before = drawing(page)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 80, y + 10, steps=4)
    page.mouse.up()
    assert (
        origin.input_value() == nearest(exploration, dx, dz, True)
        and drawing(page) != before
    )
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
    page.locator("#heart canvas").evaluate("""canvas=>{
      window.snapshot=()=>{
        const copy=document.createElement('canvas');
        copy.width=canvas.width;copy.height=canvas.height;
        const ctx=copy.getContext("2d");
        ctx.drawImage(canvas,0,0);
        return ctx.getImageData(0,0,canvas.width,canvas.height).data;
      };
      window.before=window.snapshot();
    }""")
    slider = page.locator("#time")
    play = page.locator("#play")
    assert slider.input_value() == "0"
    play.press("Enter")
    expect(slider).not_to_have_value("0")
    play.press("Space")
    assert play.inner_text() == "播放"
    slider.press("Home")
    slider.press("PageUp")
    assert int(slider.input_value()) > 0
    slider.evaluate("e=>{e.value=95;e.dispatchEvent(new Event('input'))}")
    t = int(slider.input_value())
    assert t == 95 and page.locator("#clock").inner_text() == f"{t} ms"
    first, last = page.locator("#timeline polyline").first.evaluate(
        "p=>[p.points[0].x,p.points[p.points.length-1].x]"
    )
    cursor = float(page.locator(".cursor").first.get_attribute("x1") or "-1")
    assert (cursor - first) / (last - first) == pytest.approx(
        t / int(slider.get_attribute("max") or 1)
    )
    assert page.locator("#timeline .cursor").count() == 12
    assert (
        page.locator("#timeline .cursor").evaluate_all(
            "lines=>new Set(lines.map(l=>l.getAttribute('x1'))).size"
        )
        == 1
    )
    assert start != drawing(page)
    assert page.evaluate("""()=>{
        const pixels=window.snapshot(), initial=window.before;
        let moved=0,orange=0,already=0;
        for(let i=0;i<pixels.length;i+=4){
           if(initial[i]>210&&initial[i+1]<135&&initial[i+2]<100)already++;
           if(pixels[i]>210&&pixels[i+1]<135&&pixels[i+2]<100)orange++;
           if(pixels[i]!==initial[i]||pixels[i+1]!==initial[i+1]||pixels[i+2]!==initial[i+2])moved++;
        }
        return !already && orange>50 && moved>0 && moved<pixels.length/4*.1;
    }""")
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
    """保持起点，换条件后逐点核对两种条件的波形，包括补出的四条肢体导联。"""
    page.goto(PAGE)
    page.locator("#pin").click()
    page.locator("#origin").select_option("55")
    assert page.locator("#pin").inner_text() == "解除固定"
    chart = page.locator("#timeline")
    for i in [1, 2, 3, 4]:
        page.locator("#worlds button").nth(i).press("Enter")
        assert page.locator("#origin").input_value() == "55"
        assert page.locator("#pin").inner_text() == "固定为对照"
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
        gain = 41 / max(np.abs(w).max() for w in waves)
        bounds = np.concatenate([mid[:, None] - gain * w for w in waves], axis=1)
        assert bounds.min() > 16 and bounds.max() < 108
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


def test_explore_pose(page: Page) -> None:
    """只移动电极时画面不变，改变心脏位置或朝向时要显示相应姿势。"""
    page.goto(PAGE)
    base = drawing(page)
    buttons = page.locator("#worlds button")
    buttons.nth(1).click()
    assert drawing(page) == base
    buttons.nth(2).click()
    low = drawing(page)
    assert low != base
    buttons.nth(3).click()
    assert drawing(page) not in (base, low)
    buttons.first.click()
    assert drawing(page) == base


def test_explore_guides(page: Page, exploration: dict) -> None:
    """逐条核对四个示例的规则、计数、选点、条件、对照和说明。"""
    page.goto(PAGE)
    assert page.locator("header #guides button").count() == 4
    for i, g in enumerate(exploration["guides"]):
        button = page.locator("#guides button").nth(i)
        button.press("Enter")
        assert page.locator("#origin").input_value() == str(g["source"])
        assert (
            page.locator("#worlds button").nth(g["world"]).get_attribute("aria-pressed")
            == "true"
        )
        lesson = page.locator("#lesson").inner_text()
        assert f"{g['count']} " in lesson
        assert ["-0.765", "0.973", "0.995", "0.965"][i] in lesson
        if i < 3:
            assert f"{g['other'] + 1} 号" in lesson
            assert f"{g['other'] + 1} 号对照" in page.locator("#secondary").inner_text()
        if i == 2:
            for phrase in [
                "把握最高",
                "波形最像的对侧",
                "10 号在主动脉瓣",
                "47 号在肺动脉瓣",
                "2.9 毫米",
                "校准前的 30%",
                "校准后的 18.5%",
                "5 种条件中有 5 种判错",
            ]:
                assert phrase in lesson
        if i == 3:
            for phrase in [
                "第一名答对",
                "波形最像的 2 号",
                "“典型”条件下，第一名是左冠窦",
                "“胸前电极贴高”条件下，第一名是肺动脉瓣左窦",
                "46%",
            ]:
                assert phrase in lesson
            assert lesson.count("名单包含真实部位") == lesson.count("不下结论") == 2
            assert page.locator("#pin").inner_text() == "固定为对照"
            assert "典型条件" in page.locator("#secondary").inner_text()
        screenshot(page, f"example-{i + 1}")


def test_explore_reasons(page: Page) -> None:
    """读者能看到两组相似点的分母、两种错误的变化和判左门槛。"""
    page.goto(PAGE)
    reasons = page.locator("#judgment").inner_text()
    for phrase in [
        "判错的 13 个中，有 7 个",
        "判对的 179 个中也有 14 个",
        "只能解释部分错误",
        "80 位病人中只有 17 位",
        "超过 74%",
        "校准前判错 11 个，左判右 6 个，右判左 5 个",
        "校准后判错 13 个，左判右 11 个，右判左 2 个",
        "8 人增加到 17 人",
        "13 人减少到 2 人",
        "213 人变成 215 人",
    ]:
        assert phrase in reasons


def test_explore_scope(page: Page, exploration: dict) -> None:
    """核对六行的分母、比例和名单长度，交代第一名、训练重叠与真人比较的局限。"""
    page.goto(PAGE)
    assert (
        "只学过虚拟病人，与单人报告中用真人训练的模型不同"
        in page.locator("body").inner_text()
    )
    top = page.locator("header").inner_text()
    assert "形成十二导联心电图，再看模型凭心电图能认出多少，为什么会认错。" in top
    assert "平均心脏的模拟" in top and "不能用于诊断" in top
    for i, w in enumerate(exploration["worlds"]):
        s = w["summary"]
        values = [
            (s["correct"], 192),
            (s["errors"], 192),
            (s["first"], 76),
            (s["covered"], 76),
        ]
        assert page.locator("#summary tr").nth(i).locator("td").all_text_contents()[
            1:
        ] == [*(f"{k}/{n}（{k / n:.0%}）" for k, n in values), f"{s['mean']:.2f}"]
    assert page.locator("#totals tfoot td").all_text_contents() == [
        "真人检验",
        "215/234（92%）",
        "4/234（2%）",
        "74/202（37%）",
        "173/202（86%）",
        "5.0",
    ]
    totals = page.locator("#totals").inner_text()
    for phrase in [
        "4500",
        "168 次",
        "平均躯干也参加过训练",
        "11 个部位",
        "76 个起点",
        "判错的有 0 个",
        "左右比例和各部位人数",
        "按分块均匀选取",
        "不能直接比较高低",
        "不能由模拟成绩推断真人表现",
        "第一名不能当作模型指出的位置",
        "151 人",
        "49 人",
    ]:
        assert phrase in totals
    footer = page.locator("footer").inner_text()
    for phrase in ["一家医院", "只看 V2", "CC BY 4.0"]:
        assert phrase in footer


@pytest.mark.parametrize("width,height,count", [(1280, 800, 12), (390, 844, 6)])
def test_explore_viewport(page: Page, width: int, height: int, count: int) -> None:
    """在实际窗口里切换条件，按钮和相应的导联曲线必须同时完整可见。"""
    page.set_viewport_size({"width": width, "height": height})
    page.emulate_media(color_scheme="light")
    page.goto(PAGE)
    assert page.locator(".stage .legend #pin").is_visible()
    assert page.locator("#experiment + #judgment").is_visible()
    assert page.locator("#guides button").evaluate_all(
        "bs=>bs.every(b=>b.offsetHeight<55)"
    )
    screenshot(page, f"first-{width}", False)
    page.locator("#experiment" if count == 12 else "#worlds").evaluate(
        "e=>e.scrollIntoView()"
    )
    for i in [0, 1, 2, 3, 4]:
        page.locator("#worlds button").nth(i).click()
        assert page.evaluate(
            """count=>{
            const visible=e=>{const r=e.getBoundingClientRect();return r.width>0&&r.height>0&&r.top>=0&&r.bottom<=innerHeight&&r.left>=0&&r.right<=innerWidth};
            const options=[...document.querySelectorAll('#worlds button,#change')];
            return options.length===6&&options.every(visible)&&[...document.querySelectorAll('#timeline .pvc')].filter(visible).length>=count
        }""",
            count,
        )
        if i == 1:
            screenshot(page, f"experiment-{width}", False)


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
    assert (
        page.evaluate("getComputedStyle(document.documentElement).backgroundColor")
        == "rgb(255, 255, 255)"
    )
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


@pytest.mark.parametrize("width", [1280, 390])
def test_explore_ab(page: Page, width: int, exploration: dict) -> None:
    """第三个示例两点只差几毫米。比较标记、两条线和两份模型答案。"""
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(PAGE)
    page.locator("#guides button").nth(2).click()
    assert page.locator("#heart svg text:visible").all_text_contents() == ["A", "B"]
    assert page.locator("#time-scale span").all_text_contents() == [
        "0",
        "40",
        "80",
        "120",
        "160",
        "200",
    ]
    assert page.locator("#answer-a").evaluate(
        "e=>e.getBoundingClientRect().right<=e.nextElementSibling.getBoundingClientRect().left"
    )
    for prefix, k in [("", 9), ("b-", 46)]:
        assert f"{k + 1} 号" in page.locator("#" + prefix + "actual").inner_text()
        a = exploration["worlds"][0]["answers"][k]
        assert (
            f"{a['left']:.1%}"
            in page.locator("#" + prefix + "probability").inner_text()
        )
        assert all(
            site in page.locator("#" + prefix + "candidates").inner_text()
            for site in a["list"]
        )
    boxes = page.locator("#timeline svg").evaluate_all(
        "els=>els.map(e=>[e.getBoundingClientRect().left,e.getBoundingClientRect().top,e.querySelector('text').textContent])"
    )
    assert len({b[0] for b in boxes}) == (4 if width == 1280 else 2)
    assert len({b[1] for b in boxes}) == (3 if width == 1280 else 6)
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
    assert page.locator("#timeline svg").evaluate_all("""gs=>gs.every(g=>{
      const [a,b]=Array.from(g.querySelectorAll('polyline'),p=>getComputedStyle(p));
      return a.stroke==='rgb(235, 104, 52)'&&b.stroke==='rgb(26, 26, 25)'&&parseFloat(a.strokeWidth)>parseFloat(b.strokeWidth)
    })""")
