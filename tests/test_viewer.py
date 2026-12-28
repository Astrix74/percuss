"""用合成记录核对单人命令、模型完整性和 JSON 的含义。"""

import json
import math
import shutil
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from percuss import viewer
from percuss.anatomy.sites import DETAILED, NAMES, PATCH_SITE
from percuss.cli import app
from percuss.infer.locate import locate
from percuss.metrics.classification import detailed
from percuss.signal.beats import Cluster, choose, read_csv, split
from percuss.signal.prepare import LEADS
from percuss.viewer.record import parse

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/percuss/viewer"
MODEL = PACKAGE / "layerspeed-v4"
EXAMPLE = PACKAGE / "simulated-outflow.csv"
HEADER = ",".join(LEADS)
ROW = ",".join(["0"] * 12)


def test_v2_control(tmp_path: Path) -> None:
    """从示例的 V2 波形独立核算 R 波占比和左侧概率，检查系数的方向。"""
    path = tmp_path / "sample.csv"
    shutil.copyfile(EXAMPLE, path)
    run(path)
    data = json.loads((tmp_path / "result.json").read_text())
    wave = data["leads"]["pvc"][data["leads"]["names"].index("V2")]
    ratio = max(wave) / (max(wave) - min(wave))
    params = json.loads((MODEL / "v2.json").read_text())
    expected = 1 / (1 + math.exp(-params["intercept"] - params["slope"] * ratio))
    assert data["v2"]["ratio"] == pytest.approx(ratio, abs=1e-12)
    assert data["v2"]["left"] == pytest.approx(expected, abs=1e-12)


def test_inferred_duration_limit() -> None:
    """不指定采样率时，也要按时间列推算的频率拒绝超过十分钟的记录。"""
    content = StringIO(
        "time," + HEADER + "\n" + "".join(f"{i / 500},{ROW}\n" for i in range(300001))
    )
    with pytest.raises(ValueError, match="第 300002 行.*10 分钟"):
        parse(content, None)


def run(path: Path, *args: str, code: int = 0) -> str:
    """指定独立的输出文件，检查返回码，失败时不得写出定位。"""
    out = path.with_name("result.html")
    result = CliRunner().invoke(app, ["locate", str(path), *args, "--out", str(out)])
    assert result.exit_code == code, result.output
    if code:
        assert not out.exists() and not out.with_suffix(".json").exists()
    return result.output


@pytest.mark.parametrize(
    "header,row,fs,where",
    [
        (HEADER[2:], ROW, "500", "I"),
        (HEADER + ",V2", ROW, "500", "V2"),
        (HEADER, ROW[:-1], "500", "V6"),
        (HEADER, ROW[:-2], "500", "V6"),
        (HEADER, "NaN" + ROW[1:], "500", "I"),
        (HEADER, ROW[:-1] + "inf", "500", "V6"),
        (HEADER, ROW.replace(",0", ",错", 1), "500", "II"),
        ("time," + HEADER, "0.003," + ROW, "500", "time"),
        (HEADER, ROW, "499", "--fs"),
        (HEADER, ROW, "4001", "--fs"),
        (HEADER, ROW, "1.5", "--fs"),
        (HEADER, ROW, "", "time"),
    ],
)
def test_record_errors(
    tmp_path: Path, header: str, row: str, fs: str, where: str
) -> None:
    """不许用零替代坏值，错误须指出对应的列和行或采样率选项。"""
    path = tmp_path / "input.csv"
    first = "0," + ROW if "time" in header else ROW
    path.write_text(f"{header}\n{first}\n{row}\n" + (first + "\n") * 2498)
    output = run(path, *(["--fs", fs] if fs else []), code=2)
    assert where in output
    if fs == "1.5":
        assert "整数" in output
    if where != "--fs":
        assert (
            "第 1 行"
            if header not in [HEADER, "time," + HEADER] or not fs
            else "第 3 行"
        ) in output


@pytest.mark.parametrize("samples,code", [(229, 2), (230, 3), (300000, 3), (300001, 2)])
def test_duration(tmp_path: Path, samples: int, code: int) -> None:
    """以样本数检查完整窗口和十分钟两条边界，合法的平线应进入分拍。"""
    path = tmp_path / "flat.csv"
    path.write_text(HEADER + "\n" + (ROW + "\n") * samples)
    output = run(path, "--fs", "500", code=code)
    if code == 2:
        assert f"第 {samples + 1} 行" in output and "时长" in output
        if samples == 229:
            assert "460 ms" in output and "窗口" in output
    else:
        assert "时长超出检验过的范围" in output


def test_duration_warning(tmp_path: Path) -> None:
    """短于试验组最短记录但可定位时，终端和报告都须注明时长限制。"""
    path = tmp_path / "short.csv"
    path.write_text("\n".join(EXAMPLE.read_text().splitlines()[:6402]))
    output = run(path)
    data = json.loads((tmp_path / "result.json").read_text())
    assert data["record"]["duration"] == 3.2
    for text in (output, str(data["record"]["warnings"])):
        assert "时长超出检验过的范围" in text


def test_no_pvc(tmp_path: Path) -> None:
    """一类窄心跳不能靠手工指定变成可信早搏。"""
    path = tmp_path / "narrow.csv"
    t = np.arange(3000) / 500
    wave = sum(np.exp(-(((t - i) / 0.012) ** 2)) for i in range(1, 6))
    np.savetxt(
        path, np.tile(wave, (12, 1)).T, delimiter=",", header=HEADER, comments=""
    )
    for args in ([], ["--beat", "1"]):
        output = run(path, "--fs", "500", *args, code=3)
        assert (
            "未检出可信早搏" in output
            and "第 1 组" in output
            and "5 次" in output
            and "ms" in output
        )


def test_manual_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """边界和宽度都合格才允许改选，随后按新早搏宽度重选正常心跳。"""
    from percuss.signal import beats

    path = tmp_path / "record.csv"
    path.write_text(HEADER + "\n" + (ROW + "\n") * 2500)
    x = np.random.default_rng(2).normal(size=(12, 460))
    groups = [
        Cluster(n, 150, 150 + w, valid, q, np.roll(x, i, axis=0))
        for i, (n, w, valid, q) in enumerate(
            [
                (5, 65, True, 1.0),
                (8, 90, True, 1.0),
                (2, 130, True, 0.5),
                (1, 150, False, 1.0),
                (2, 80, True, 0.9),
            ]
        )
    ]
    monkeypatch.setattr(beats, "split", lambda *_: groups)
    for num, reason in [("0", "编号"), ("6", "编号"), ("4", "边界"), ("1", "宽度")]:
        assert reason in run(path, "--fs", "500", "--beat", num, code=2)
    assert "整数" in run(path, "--fs", "500", "--beat", "三", code=2)
    run(path, "--fs", "500", "--beat", "5")
    data = json.loads((tmp_path / "result.json").read_text())
    record = data["record"]
    assert record["manual"] and (record["pvc"], record["sinus"]) == (5, 1)
    assert "人工" in str(record["warnings"])
    assert data["abstain"] == "与最接近的模拟心跳差别过大"
    assert data["left"] is not None and len(data["sites"]) == 15
    assert np.array_equal(data["leads"]["pvc"], groups[4].beat("ectopic").signal)
    assert np.array_equal(data["leads"]["sinus"], groups[0].beat("sinus").signal)


def test_no_sinus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """只检出可信早搏时保留定位，说明缺少正常心跳。"""
    from percuss.signal import beats

    path = tmp_path / "record.csv"
    path.write_text(HEADER + "\n" + (ROW + "\n") * 2500)
    group = Cluster(
        2, 135, 245, True, 1.0, np.random.default_rng(3).normal(size=(12, 460))
    )
    monkeypatch.setattr(beats, "split", lambda *_: [group])
    run(path, "--fs", "500")
    data = json.loads((tmp_path / "result.json").read_text())
    assert data["record"]["sinus"] is data["leads"]["sinus"] is None
    assert "正常心跳" in str(data["record"]["warnings"])
    assert data["left"] == locate(MODEL, group.beat("ectopic")).left


def test_frozen_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """逐一与冻结清单对照，每个文件各损坏一个字节后都须停止。"""
    original = json.loads((ROOT / "study/frozen.json").read_text())["run_sha256"]
    source = "library-layerspeed-v4/train-4500-paired/ensemble/"
    hashes = {
        k.removeprefix(source): v for k, v in original.items() if k.startswith(source)
    }
    assert len(hashes) == 6
    model = shutil.copytree(MODEL, tmp_path / MODEL.name)
    path = tmp_path / "input.csv"
    shutil.copyfile(EXAMPLE, path)
    monkeypatch.setattr(viewer, "MODEL", model)
    for name in [*hashes, "v2.json"]:
        file = model / name
        content = file.read_bytes()
        if name in hashes:
            assert sha256(content).hexdigest() == hashes[name]
        file.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
        assert "校验" in run(path, code=1)
        file.write_bytes(content)


def test_simulated_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """改名、换列和大小写后仍识别模拟数据，时间列可独立恢复采样率。"""
    monkeypatch.chdir(tmp_path)
    assert EXAMPLE.stat().st_size < 1_000_000
    marker, header, *rows = EXAMPLE.read_text().splitlines()
    assert marker == "# 模拟数据"
    path = tmp_path / "renamed.csv"
    path.write_text(
        marker
        + "\n"
        + "\n".join(
            ",".join(row.split(",")[::-1]) for row in [header.swapcase(), *rows]
        )
    )
    result = CliRunner().invoke(app, ["locate", str(path)])
    assert result.exit_code == 0
    data = json.loads(Path("report.json").read_text())
    r = data["record"]
    assert r["simulated"] and not r["manual"] and r["fs"] == 2000
    assert r["duration"] == 5.5 and r["pvc"] != r["sinus"] and r["sinus"] is not None
    assert data["abstain"] is None and data["left"] < 0.2
    assert data["model"]["name"] == MODEL.name
    assert len(data["model"]["sha256"]) == 7 and data["version"] == 1
    assert len(data["matches"]) == 5
    assert np.shape(data["matches"][0]["wave"]) == (8, 40)
    assert np.shape(data["leads"]["pvc"]) == (8, 40)
    assert len(data["leads"]["ms"]) == 40 and data["leads"]["names"][3] == "V2"
    assert "time" in run(path, "--fs", "1000", code=2)
    shutil.copyfile(EXAMPLE, path)
    run(path, "--fs", "2000")
    assert json.loads(Path("result.json").read_text()) == data


def test_exam_candidates(tmp_path: Path) -> None:
    """按终考的排序和累计方式独立取名单，明确排除未评分的四类。"""
    path = tmp_path / "input.csv"
    path.write_text(
        "\n".join(
            line.split(",", 1)[1] for line in EXAMPLE.read_text().splitlines()[1:]
        )
    )
    run(path, "--fs", "2000")
    data = json.loads((tmp_path / "result.json").read_text())
    assert not data["record"]["simulated"]
    pvc, sinus = choose(split(read_csv(path)))
    assert pvc and sinus
    answer = locate(MODEL, pvc.beat("ectopic"), sinus.beat("sinus"))
    assert data["left"] == answer.left and np.array_equal(
        data["patches"], answer.patches
    )
    probs = detailed(answer.patches[None])[0]
    order = np.argsort(-probs, kind="stable")
    size = 1 + int((probs[order].cumsum() < 0.8).sum())
    expected = [NAMES[i] for i in DETAILED[order[:size]]]
    assert expected != answer.region
    assert [s["name"] for s in data["sites"] if s["candidate"]] == expected
    sites = {s["name"]: s for s in data["sites"]}
    assert set(sites) == set(NAMES)
    for i, name in enumerate(NAMES):
        s = sites[name]
        assert s["probability"] == pytest.approx(answer.patches[PATCH_SITE == i].sum())
        assert s["side"] == ("左" if i < 6 or i == 13 else "右")
        if i in DETAILED:
            assert s["conditional"] == pytest.approx(probs[list(DETAILED).index(i)])
        else:
            assert s["conditional"] is None and not s["candidate"]
    assert data["outside"] == pytest.approx(
        sum(sites[k]["probability"] for k in ("NCC", "RVOTOther", "LV", "RV"))
    )
    assert "未经检验" in str(data["record"]["warnings"])
