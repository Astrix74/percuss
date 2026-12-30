"""用试验组原始记录逐人比较命令与研究流程，只保留汇总。"""

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from scipy.signal import resample_poly
from typer.testing import CliRunner

from percuss.anatomy.sites import DETAILED, NAMES
from percuss.cli import app
from percuss.data.pilot import pilot_ids
from percuss.infer import origin
from percuss.infer.ensemble import replay
from percuss.learn.records import dataset
from percuss.signal.beats import choose, paired_windows, read_csv, split
from percuss.signal.prepare import LEADS, fraction
from percuss.study.records import cohort
from percuss.study.scoring import logistic

pytestmark = pytest.mark.realdata
FINAL = Path("runs/origin/final")
SOURCE = Path("runs/open-check/source/otva")


def test_origin_replay() -> None:
    """在全部双拍记录上比较训练产物和改名后的随包组合。"""
    data = dataset(SOURCE / "PVCVTRawECGData.zip", SOURCE / "Diagnosis.xlsx")
    reference = replay(
        FINAL, {"relative": data.long.relative(), "candidate3": data.short}
    )
    origin.verify()
    current = replay(
        origin.MODEL, {"per-beat": data.long.relative(), "transfer": data.short}
    )
    assert current.shape == (314, 11) and np.array_equal(current, reference)
    for old, new in (("relative", "per-beat"), ("candidate3", "transfer")):
        for filename in ("settings.json", "weights.safetensors"):
            assert (FINAL / old / filename).read_bytes() == (
                origin.MODEL / new / filename
            ).read_bytes()


@dataclass
class Comparison:
    """汇总原采样率和降采样的选拍及概率差异。"""

    fs: int = 0
    complete: int = 0
    rejected: int = 0
    same: int = 0
    site_error: float = 0
    left_error: float = 0
    v2_error: float = 0
    shortest: float = float("inf")
    longest: float = 0
    short_exact: int = 0
    reports: int = 0
    both: int = 0
    similar: int = 0
    passed: int = 0
    changed: int = 0
    max_change: float = 0


def export(signal: np.ndarray, fs: int) -> dict | None:
    """导出不带身份信息的记录，保留双精度，读回结果后立即清理。"""
    with TemporaryDirectory() as folder:
        path = Path(folder) / "input.csv"
        np.savetxt(
            path,
            signal.T,
            fmt="%.17g",
            delimiter=",",
            header=",".join(LEADS),
            comments="",
        )
        out = path.with_name("report.html")
        result = CliRunner().invoke(
            app, ["locate", str(path), "--fs", str(fs), "--out", str(out)]
        )
        target = out.with_suffix(".json")
        if result.exit_code == 3 and not target.exists():
            return None
        if result.exit_code != 0:
            pytest.fail("试验组 CSV 未能生成报告。", pytrace=False)
        return json.loads(target.read_text())


def candidates(report: dict) -> set[str]:
    """名单按部位集合比较，不把顺序变化算成增减。"""
    return {s["name"] for s in report["sites"] if s["candidate"]}


@pytest.fixture(scope="module", params=[500, 1000])
def comparison(request: pytest.FixtureRequest) -> Comparison:
    """从原始记录重新分拍，逐组比较处理后的全部八导联。"""
    summary = Comparison()
    summary.fs = request.param
    pilot = cohort(Path("data"))
    keep = pilot["has_pvc"] & pilot["has_sinus"]
    ratios = fraction(pilot["x"][keep, :8].astype(float))[:, None]
    v2, _ = logistic(ratios, pilot["left"][keep], ratios, 1000, False)
    controls = dict(zip(pilot["ids"][keep], v2, strict=True))
    for key in pilot_ids():
        signal = read_csv(Path("data/otva/pilot") / f"{key}.csv")
        groups = split(signal)
        pvc, sinus = choose(groups)
        report = export(signal, 2000)
        if pvc is None and report is None:
            summary.rejected += 1
            continue
        if pvc is None or sinus is None or report is None:
            continue
        summary.complete += 1
        p, s = pvc.beat("ectopic"), sinus.beat("sinus")
        pair = paired_windows(signal)
        if pair is None:
            pytest.fail("原流程未能提取双拍。", pytrace=False)
        from percuss.infer.waves import Waves

        prob = replay(
            FINAL,
            {
                "relative": Waves.multiple([pair]).relative(),
                "candidate3": Waves.single(pair.short[None]),
            },
        )[0]
        left = float(prob[:5].sum())
        sites = {s["name"]: s["probability"] for s in report["sites"]}
        actual = np.array([sites[NAMES[i]] for i in DETAILED])
        record = report["record"]
        duration = signal.shape[1] / 2000
        summary.shortest = min(summary.shortest, duration)
        summary.longest = max(summary.longest, duration)
        if duration < 5 and np.array_equal(prob, actual) and left == report["left"]:
            summary.short_exact += 1
        if (
            groups[record["pvc"] - 1] is pvc
            and groups[record["sinus"] - 1] is sinus
            and np.array_equal(p.signal, report["leads"]["pvc"])
            and np.array_equal(s.signal, report["leads"]["sinus"])
        ):
            summary.same += 1
        summary.site_error = max(summary.site_error, float(np.max(abs(prob - actual))))
        summary.left_error = max(summary.left_error, abs(left - report["left"]))
        summary.v2_error = max(
            summary.v2_error, abs(controls[key] - report["v2"]["left"])
        )
        low = export(resample_poly(signal, 1, 2000 // summary.fs, axis=1), summary.fs)
        if low is None:
            continue
        summary.reports += 1
        summary.changed += int(candidates(low) != candidates(report))
        if low["leads"]["sinus"] is None:
            continue
        summary.both += 1
        delta = abs(low["left"] - left)
        summary.max_change = max(delta, summary.max_change)
        if all(
            np.corrcoef(wave.ravel(), np.ravel(low["leads"][kind]))[0, 1] >= 0.8
            for wave, kind in [(p.signal, "pvc"), (s.signal, "sinus")]
        ):
            summary.similar += 1
            summary.passed += int(delta <= 0.05)
    return summary


def test_pilot_csv(comparison: Comparison) -> None:
    """完整记录的两组波形逐点相等，原流程拒绝的四份也必须拒绝。"""
    assert (comparison.complete, comparison.same, comparison.rejected) == (80, 80, 4)
    assert comparison.site_error <= 1e-6 and comparison.left_error <= 1e-6
    assert comparison.v2_error <= 1e-6
    assert (comparison.shortest, comparison.longest, comparison.short_exact) == (
        3.9675,
        59.321,
        5,
    )


def test_pilot_500_hz(comparison: Comparison) -> None:
    """以原来的八十人为分母，缺少任一类心跳都不计入通过人数。"""
    print(
        f"原采样率下，选拍一致 {comparison.same} 人，部位、左侧和 V2 概率最大差分别为 "
        f"{comparison.site_error}、{comparison.left_error}、{comparison.v2_error}。"
        f"降至 {comparison.fs} Hz 后，生成报告 {comparison.reports} 人，两类齐全 {comparison.both} 人，"
        f"相关达标 {comparison.similar} 人，全部达标 {comparison.passed} 人。"
        f"两类齐全者左侧概率最大变化为 {comparison.max_change}。"
        f"可比较的名单中有 {comparison.changed} 人的候选部位发生变化。"
    )
    assert comparison.complete == 80
    assert comparison.passed >= 76
