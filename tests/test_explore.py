"""检查离线教学页面、查表数据和自动选出的示例，默认测试只读随包文件。"""

import base64
import json
import re
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from checks.pages.explore import waveform
from percuss.anatomy.sites import DETAILED, NAMES, PATCH_SITE
from percuss.cli import app
from percuss.infer.bundle import MODEL
from percuss.physics.activation import Tissue

PAGE = Path(__file__).resolve().parents[1] / "src/percuss/viewer" / "explore.html"


def test_explore_command(tmp_path: Path, monkeypatch) -> None:
    """默认和指定路径都应原样复制页面，目录和不可写路径应分别报错。"""
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    for args, page in [
        ([], Path("explore.html")),
        (["--out", "互动.html"], Path("互动.html")),
    ]:
        result = runner.invoke(app, ["explore", *args])
        assert result.exit_code == 0 and page.read_bytes() == PAGE.read_bytes()
    for target, code, reason in [(".", 2, "目录"), ("不存在/互动.html", 1, "无法写入")]:
        result = runner.invoke(app, ["explore", "--out", target])
        assert result.exit_code == code and reason in result.output


def test_explore_data(exploration: dict) -> None:
    """核对页面中整份二进制数据、起点、五组条件、激动表和离线大小。"""
    html = PAGE.read_text()
    embedded = html.split('id="data">')[1].split("</script>")[0]
    assert (
        base64.b64decode(embedded, validate=True)
        == Path("viewer/explore.bin").read_bytes()
    )
    assert "connect-src 'none'" in html and "default-src 'none'" in html
    files = [
        *MODEL.iterdir(),
        *(f for f in MODEL.with_name("origin-v5").rglob("*") if f.is_file()),
        PAGE.with_name("origin-pairs.json"),
        PAGE,
        PAGE.with_name("report.html"),
        PAGE.with_name("pairs.json"),
        PAGE.with_name("simulated-outflow.csv"),
    ]
    assert sum(f.stat().st_size for f in files) < 40_000_000
    origins = exploration["origins"]
    assert len({o["node"] for o in origins}) == len(origins) == 192
    for patch, o in zip(np.repeat(PATCH_SITE, 4), origins, strict=True):
        assert o["site"] == NAMES[patch]
        assert o["left"] == (patch < 6 or patch == 13)
        assert o["scored"] == (patch in DETAILED)
    worlds = exploration["worlds"]
    assert [w["name"] for w in worlds] == ["base", "v25", "low", "upright", "slow"]
    assert [w["timing"] for w in worlds] == [0, 0, 0, 0, 1]
    for world in worlds:
        assert len(world["answers"]) == len(world["waves"]) == 192
        for i, wave in enumerate(world["waves"]):
            assert wave.shape[0] == 8 and np.isfinite(wave).all() and wave.std() > 0
            assert exploration["times"][world["timing"], i].max() <= 2 * (
                wave.shape[1] - 1
            )


def test_explore_summary(exploration: dict) -> None:
    """从逐个答案独立统计五行结果，并核对换条件后高把握误判的起点数。"""
    origins = exploration["origins"]
    worlds = exploration["worlds"]
    left = np.array([o["left"] for o in origins])
    scored = np.array([o["scored"] for o in origins])
    p = np.array([[a["left"] for a in w["answers"]] for w in worlds])
    hit = np.array(
        [
            [o["site"] in a["list"] for o, a in zip(origins, w["answers"], strict=True)]
            for w in worlds
        ]
    )
    right = (p >= 0.5) == left
    confident = np.maximum(p, 1 - p) >= 0.8
    for k, w in enumerate(worlds):
        assert w["summary"] == {
            "correct": right[k].sum(),
            "errors": (~right[k] & confident[k]).sum(),
            "covered": hit[k, scored].sum(),
            "total": scored.sum(),
            "first": sum(
                o["site"] == a["list"][0]
                for o, a in zip(origins, w["answers"], strict=True)
                if o["scored"]
            ),
            "mean": np.mean(
                [
                    len(a["list"])
                    for o, a in zip(origins, w["answers"], strict=True)
                    if o["scored"]
                ]
            ),
        }
    assert (
        exploration["switched"]
        == (right[0] & ~right[1:] & confident[1:]).any(axis=0).sum()
    )


def coefficient(x: np.ndarray, y: np.ndarray) -> float:
    """在共同时间段内把各导联首尾相接，用中心化的向量夹角核对相关系数。"""
    n = min(x.shape[1], y.shape[1])
    u, v = (w[:, :n].flatten() for w in (x, y))
    u -= u.mean()
    v -= v.mean()
    return float((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)))


def test_explore_examples(exploration: dict) -> None:
    """遍历全部点对和条件，独立核对四个示例的入选数、排序与对照。"""
    origins = exploration["origins"]
    worlds = exploration["worlds"]
    left = np.array([o["left"] for o in origins])
    waves = worlds[0]["waves"]
    different, similar, wrong, change = exploration["guides"]
    pairs = [[], []]
    for i, a in enumerate(origins):
        for j in range(i + 1, len(origins)):
            b = origins[j]
            r = coefficient(waves[i], waves[j])
            if left[i] != left[j] and r <= 0:
                pairs[0].append((r, i, j))
            if (
                left[i] == left[j]
                and a["site"] != b["site"]
                and r >= 0.95
                and np.linalg.norm(np.subtract(a["origin"], b["origin"])) >= 20
            ):
                pairs[1].append((-r, i, j))
    for example, group in zip((different, similar), pairs, strict=True):
        _, i, j = min(group)
        assert example == {"count": len(group), "source": i, "other": j, "world": 0}
    p = np.array([a["left"] for a in worlds[0]["answers"]])
    error = np.where(left, 1 - p, p)
    k = error.argmax()
    opposites = np.flatnonzero(left != left[k])
    best = max(opposites, key=lambda j: coefficient(waves[k], waves[j]))
    assert wrong == {
        "count": (error >= 0.8).sum(),
        "source": k,
        "other": best,
        "world": 0,
    }

    top = np.array([[a["list"][0] for a in w["answers"]] for w in worlds])
    hit = top == [o["site"] for o in origins]
    eligible = hit[0] & [o["scored"] for o in origins]
    candidates = np.argwhere(eligible & ~hit[1:])
    _, k, w = min(
        (-coefficient(waves[i], worlds[j + 1]["waves"][i]), i, j + 1)
        for j, i in candidates
    )
    assert change == {
        "count": len(set(candidates[:, 1])),
        "source": k,
        "other": None,
        "world": w,
    }


def test_explore_calibration(exploration: dict) -> None:
    """用赔率反推全部校准前概率，再核对两类错误数和最相似起点的方向。"""
    with np.load(MODEL / "calibration.npz") as z:
        scale = float(np.exp(z["intercept"]))
        exponent = float(z["slope"])
    assert abs(exploration["threshold"] - 1 / (1 + scale ** (1 / exponent))) < 1e-12
    worlds = exploration["worlds"]
    p = np.array([[a["left"] for a in w["answers"]] for w in worlds])
    raw = 1 / (1 + ((1 - p) * scale / p) ** (1 / exponent))
    np.testing.assert_allclose(
        [[a["rawLeft"] for a in w["answers"]] for w in worlds], raw, rtol=0, atol=1e-12
    )
    left = np.array([o["left"] for o in exploration["origins"]])
    for key, prob in [("before", raw[0]), ("after", p[0])]:
        assert exploration[key] == {
            "missed": np.sum(left & (prob < 0.5)),
            "false": np.sum(~left & (prob >= 0.5)),
        }
    waves = worlds[0]["waves"]
    closest = [
        max(
            (j for j in range(len(waves)) if i != j),
            key=lambda j: coefficient(x, waves[j]),
        )
        for i, x in enumerate(waves)
    ]
    opposite = left[closest] != left
    right = (p[0] >= 0.5) == left
    assert exploration["opposite"] == {
        "correct": opposite[right].sum(),
        "wrong": opposite[~right].sum(),
    }


def test_explore_published() -> None:
    """用真人检验汇总核对分母、覆盖和长度，用事后统计核对第一名与左右判断。"""
    published = json.loads(Path("study/results.json").read_text())
    totals = Path("study/results.md").read_text()
    html = PAGE.read_text().split("</main>")[0]
    rows = [
        [part.strip() for part in line.split("|")[1:-1]]
        for line in totals.splitlines()
        if line.startswith(("| 校准前 |", "| 校准后 |"))
    ]
    prior, after = [list(map(int, row[1:])) for row in rows if len(row) == 6]
    first = int(next(row[-1] for row in rows if len(row) == 5 and row[0] == "校准后"))
    assert "校准用的 80 人里只有 17 人来自左侧" in totals
    summary = html.split('<section id="totals">')[1].split("</section>")[0]
    assert re.findall(r"<th>(.*?)</th>", summary) == [
        "条件",
        "左右判对",
        "把握至少八成却判错",
        "第一名就是真实部位",
        "名单包含真实部位",
        "名单平均几个",
    ]
    assert (
        f"左侧判成右侧的从 {prior[1]} 人增加到 {after[1]} 人，右侧判成左侧的从 {prior[2]} 人减少到 {after[2]} 人。总共答对的人数从 {prior[0]} 人变成 {after[0]} 人。"
        in html
    )
    for claim in [
        "校准后有 151 人的第一名都是肺动脉瓣左窦，它在校准用的病人里最常见，答对的 74 人里有 49 人就是这个部位。",
        "第一名不能当作模型指出的位置。",
    ]:
        assert claim in totals and claim in html
    n, m = published["primary"]["n"], published["sites"]["n"]
    metrics = published["sites"]["methods"]["main"]
    covered = round(metrics["coverage"]["estimate"] * m)
    cells = re.findall(
        r"<td>(.*?)</td>", summary.split("<tfoot>")[1].split("</tfoot>")[0]
    )
    assert cells == [
        "真人检验",
        *(
            f"{k}/{d}（{k / d:.0%}）"
            for k, d in [(after[0], n), (after[4], n), (first, m), (covered, m)]
        ),
        f"{metrics['size']['estimate']:.1f}",
    ]


def test_activation_midpoint() -> None:
    """只给左臂一个节点的权重，I 导联升到一半时应正好轮到该前沿线经过该节点。"""
    weights = np.zeros((9, 1))
    weights[1, 0] = 1
    activation = np.array([50.0])
    lead = waveform(weights, activation, Tissue().slope)[0]
    midpoint = np.interp(
        lead.max() / 2, lead[: lead.argmax() + 1], np.arange(lead.argmax() + 1)
    )
    assert abs(midpoint - activation[0]) <= 1
