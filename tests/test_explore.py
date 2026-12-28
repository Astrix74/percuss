"""检查离线教学页面、查表数据和自动选出的示例，默认测试只读随包文件。"""

import base64
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from percuss.anatomy.sites import DETAILED, NAMES, PATCH_SITE
from percuss.cli import app
from percuss.viewer import MODEL

PAGE = MODEL.parent / "explore.html"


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
        PAGE,
        PAGE.with_name("report.html"),
        PAGE.with_name("simulated-outflow.csv"),
    ]
    assert sum(f.stat().st_size for f in files) < 20_000_000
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
    """从逐个答案独立统计五行结果，并重算示例的全部候选和选中下标。"""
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
        }
    different, similar, change = exploration["guides"]
    pairs = [[], []]
    for i, a in enumerate(origins):
        for j in range(i + 1, 192):
            b = origins[j]
            x, y = (worlds[0]["waves"][k] for k in (i, j))
            n = min(x.shape[1], y.shape[1])
            u, v = (w[:, :n].astype(float).ravel() for w in (x, y))
            u -= u.mean()
            v -= v.mean()
            r = (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))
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
        assert example["count"] == len(group)
        assert (example["source"], example["other"]) == min(group)[1:]
    assert not (right[0] & ~right[1:] & confident[1:]).any()
    missing = right[0] & right[1:] & ~hit[1:] & scored
    assert change["fallback"] and change["count"] == missing.any(axis=0).sum()
    assert np.argwhere(missing & hit[0]).tolist() == [
        [change["world"] - 1, change["source"]]
    ]
