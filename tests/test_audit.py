"""核对考试世界、原模型权重和最近邻预测。"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from percuss.anatomy.torso import Torso
from percuss.audit import controls, scoring
from percuss.audit import worlds as w
from percuss.audit.exam import closest
from percuss.infer.folds import Fold
from percuss.metrics.bootstrap import Sample, weights
from percuss.metrics.classification import side_metrics
from percuss.run import save
from percuss.signal.prepare import unit
from percuss.simulate.patient import Pose


def test_strict_zero_and_paths(tmp_path: Path) -> None:
    """相邻浮点值和符号不同的零都应阻断检查，模型目录不得与正式权重混写。"""
    a = np.zeros(2, np.float32)
    w.require_identical(a, a.copy(), 0)
    for value in (-0.0, np.nextafter(np.float32(0), np.float32(1))):
        b = a.copy()
        b[0] = value
        with pytest.raises(ValueError, match="逐位"):
            w.require_identical(a, b, 0)
    fold = Fold(0, tmp_path / "existing", a, a, a)
    root = w.audit_root(tmp_path)
    assert controls.weight_path(root, fold, "x2") == fold.weight
    assert all(
        controls.weight_path(root, fold, k).is_relative_to(root)
        for k in controls.TRAINING
        if k != "x2"
    )


def test_mixed_and_electrodes() -> None:
    """混合抽样与调用顺序无关，移动两枚电极不应改变定位躯干和其他电极。"""
    assert len(w.WORLDS) == len(set(w.WORLDS)) == 18
    for i in range(10):
        choice = w.changes("mix3", i)
        assert len(choice) == 3 and choice < w.changes("all6", i)
        assert choice == w.changes("mix3", i)
    p = w.moved(Pose(), w.changes("all6", 4))
    assert p == replace(Pose(), x=0, y=-15, z=5, up=-25)
    e = np.column_stack((np.arange(9) * 100.0, np.zeros((9, 2))))
    points = np.vstack([e, e + [0, 0, 25], e + [0, 0, 50]])
    torso = Torso(points, np.repeat(np.arange(27)[:, None], 3, axis=1), e)
    anchor = torso.anchor.copy()
    moved = w.raised(torso, e, 50)
    np.testing.assert_array_equal(torso.anchor, anchor)
    np.testing.assert_array_equal(moved[3:5], points[21:23])
    np.testing.assert_array_equal(
        np.delete(moved, [3, 4], axis=0), np.delete(e, [3, 4], axis=0)
    )


def test_nearest_and_wrong_side() -> None:
    """逐拍相关只在传入的训练库检索，自信错分母为对应真实侧。"""
    waves = np.random.default_rng(8).normal(size=(4, 8, 40)).astype(np.float32)
    corr, index = closest(waves[[2, 0]] * 3 + 2, unit(waves))
    np.testing.assert_array_equal(index, [2, 0])
    np.testing.assert_allclose(corr, 1, atol=2e-6)
    s = Sample(weights(4, 20), np.arange(4))
    side = side_metrics(
        s, np.array([0.2, 0.7, 0.8, 0.9]), np.array([True, True, False, False])
    )
    assert side["wrong_left"][0] == 0.5
    assert side["wrong_right"][0] == 1.0
    assert side["size"][0] == 1.25
    assert side["cover"][0] == 0.25


def test_possible_cause_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """只让一项低于门槛，核对方向、长度和前窦概率缺一不可。"""
    # 真人与原条件相差 20。边界向量长度为 10，与真人方向的余弦为 0.7。
    cases = {
        "base": (0.0, 0.0, 0.0),
        "pilot": (20.0, 0.0, 0.1),
        "boundary": (7.0, np.sqrt(51), 0.1),
        "direction": (6.0, 8.0, 0.1),
        "length": (9.0, 0.0, 0.1),
        "probability": (12.0, 0.0, 0.0),
    }
    monkeypatch.setattr(scoring, "WORLDS", tuple(k for k in cases if k != "pilot"))
    for name, (a, b, change) in cases.items():
        # 保留点估计和一次相同的重抽，前窦增加的概率从另一部位扣除。
        areas = [a, b, 0, 0, 0, 0, 0, 0]
        probs = np.zeros(15)
        other = 0.05 if name == "probability" else 0.0
        probs[6:9] = [0.4 + change, 0.6 - change - other, other]
        save(
            tmp_path / name / "statistics.npz",
            **{f"area_{i}": np.full(2, v, dtype=float) for i, v in enumerate(areas)},
            **{f"prob_{i}": np.full(2, v) for i, v in enumerate(probs)},
        )
    results = scoring.summarize(tmp_path)
    assert {k for k, v in results.items() if v["possible"]} == {"boundary"}
