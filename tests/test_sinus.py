"""用合成波形验证正常心跳的判定、版本隔离和配对比较。"""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from percuss.data.pilot import Pilot
from percuss.infer import library
from percuss.infer.calibrate import PilotScores, compare_sinus
from percuss.infer.training import training_directory
from percuss.physics import simulation
from percuss.run import save, write_json
from study.comparison import sinus_directions


def test_directions() -> None:
    """五个导联分别按 QRS 净面积判断，零面积和窗口外的符号不应算作命中。"""
    waves = np.full((4, 8, 40), -10.0)
    waves[:, :, 2:26] = 1.0
    waves[:, 2, 2:26] = -1.0
    waves[0, 0, 2:26] = 0
    waves[:2, 6, 2:26] = -1
    waves[:3, 2, 2:26] = 1
    assert sinus_directions(waves) == {
        "sinus_I": 0.75,
        "sinus_II": 1.0,
        "sinus_V5": 0.5,
        "sinus_V6": 1.0,
        "sinus_V1": 0.25,
    }


@pytest.mark.parametrize(
    ("failures", "eligible", "use_sinus"),
    [
        ((), True, True),
        (("rv_up",), False, True),
        (("volume",), False, True),
        (("sinus_V1",), True, False),
        (("sinus_width",), True, False),
        (("sinus_corr",), True, False),
        (("right_pvc_corr",), False, True),
        (("left_pvc_width",), True, True),
        (("right_pvc_width", "sinus_width"), True, False),
        (("right_pvc_width", "left_pvc_width", "sinus_V1"), True, False),
        (("left_pvc_corr", "right_pvc_width", "sinus_corr"), False, False),
    ],
)
def test_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failures: tuple[str, ...],
    eligible: bool,
    use_sinus: bool,
) -> None:
    """分别核对全项通过、允许继续和主模型输入，宽度超限必须如实记为未通过。"""
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "study"))
    check = importlib.import_module("check")
    fixed = {
        "sphere": 0,
        "volume": 0,
        "rotation": 0,
        "rv_down": 1,
        "rv_up": 1,
        "lcc": 1,
        "apex": 1,
        "left": 1,
        "right": 1,
    }
    values = {f"sinus_{name}": 0.75 for name, _, _ in check.SINUS_LEADS}
    for key in check.GROUPS:
        values[key + "_corr"] = 1.0
        values[key + "_width"] = 0.0
    for failure in failures:
        if failure in fixed:
            fixed[failure] = 1 if failure == "volume" else 0
        else:
            values[failure] = 13 if failure.endswith("width") else 0
    splits = SimpleNamespace(
        ids=np.arange(80), excluded={"708534", "793530", "852429", "907714"}
    )
    monkeypatch.setattr(check, "prepare_models", lambda *a: None)
    monkeypatch.setattr(check, "read_pilot", lambda *a: splits)
    monkeypatch.setattr(check, "sheets", lambda *a: None)
    monkeypatch.setattr(check, "physical", lambda *a: fixed.copy())
    monkeypatch.setattr(check, "cohort", lambda *a: values.copy())
    assert check.physics(tmp_path, tmp_path, 1, {}) is (not failures)
    record = json.loads((tmp_path / "check/physics.json").read_text())
    assert record["passed"] is (not failures)
    assert sum(not row["passed"] for row in record["checks"]) == len(failures)
    for row in record["checks"]:
        if row["name"].endswith("宽度差"):
            assert row["limit"] == 12
    assert record["eligible"] is eligible and record["use_sinus"] is use_sinus


def test_versioned_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """切换输入时复用完整波形，改变物理版本时拒绝旧检查和案例库。"""
    calls = []

    def generate(data, runs, folder, cases, seed, jobs, on_complete) -> None:
        """生成一个可辨认的合成小块，用调用次数检查缓存。"""
        calls.append(simulation.PHYSICS_VERSION)
        for case in cases:
            save(folder / f"{case.index}.npz", sinus=np.full((8, 40), len(calls)))
        on_complete()

    def build(use_sinus: bool) -> Path:
        """保存本次检查结论，并通过实际生成入口选择目录。"""
        write_json(
            tmp_path / "check/physics.json",
            {
                "physics_version": simulation.PHYSICS_VERSION,
                "eligible": True,
                "use_sinus": use_sinus,
            },
        )
        library.build(tmp_path, tmp_path, 1, 1)
        root, manifest = library.current_library(tmp_path)
        assert manifest["use_sinus"] == use_sinus
        return root

    monkeypatch.setattr(library, "generate", generate)
    first = build(True)
    morphology = simulation.physics_root(tmp_path) / "morphology"
    paired = training_directory(first, 1, True)
    save(paired / "fold-0/exam.npz", version=np.array(1))
    assert first == build(False) and len(calls) == 1
    pvc = training_directory(first, 1, False)
    assert pvc != paired and not (pvc / "fold-0/exam.npz").exists()
    monkeypatch.setattr(simulation, "PHYSICS_VERSION", "test-new")
    assert simulation.physics_root(tmp_path) / "morphology" != morphology
    with pytest.raises(ValueError, match="版本"):
        library.plan(tmp_path)
    with pytest.raises(ValueError, match="版本"):
        library.load_library(first)
    second = build(False)
    assert first != second and len(calls) == 2
    assert training_directory(second, 1, False) != pvc
    assert (paired / "fold-0/exam.npz").exists()


def test_paired_metrics() -> None:
    """主模型能完全排序而对照次序相反时，重抽后的 AUC 差应恒为一。"""
    left = np.arange(12) < 6
    waves = np.zeros((12, 8, 40))
    pilot = Pilot(
        np.arange(12),
        np.empty(0),
        left,
        np.r_[np.zeros(6), np.full(4, 6), -1, -1],
        waves,
        waves,
        np.ones(12, bool),
    )

    def scores(perfect: bool) -> PilotScores:
        """构造同一批人的两次预测，侧别与部位损失的配对差固定。"""
        side = np.arange(12, dtype=float) + (0 if perfect else 1)
        site = np.arange(10, dtype=float) + (2 if perfect else 0)
        return PilotScores(
            {
                "auc": float(perfect),
                "side_loss": float(side.mean()),
                "site_loss": float(site.mean()),
                "patients": 12,
                "detailed": 10,
            },
            np.empty(0),
            (left if perfect else ~left).astype(float),
            (left if perfect else ~left).astype(float),
            side,
            site,
        )

    paired = compare_sinus(scores(True), scores(False), pilot)
    for key, delta in (("auc", 1), ("side_loss", -1), ("site_loss", 2)):
        assert paired[key]["difference"] == delta
        assert paired[key]["ci95"] == [delta, delta]
        assert paired[key]["patients"] == (10 if key == "site_loss" else 12)
