"""检查校准、输入对照和候选波形检索。"""

import numpy as np
import pytest

from percuss.anatomy.sites import (
    DETAILED,
    PATCH_LEFT,
    PATCH_SITE,
)
from percuss.data.pilot import Pilot
from percuss.infer.calibrate import PilotScores, compare_sinus, evaluate, fit
from percuss.infer.locate import region, representatives, similarity
from percuss.metrics.classification import detailed, left_score


def test_calibration() -> None:
    """校准后左右与分块之和一致，未知和未细分部位只参与左右损失。"""
    rng = np.random.default_rng(6)
    raw = rng.dirichlet(np.ones(48), 35)
    sites = np.r_[np.tile(DETAILED, 3), -1, 12]
    left = (sites >= 0) & (sites < 6)
    values = fit(raw, left, sites)
    calibrated = values.apply(raw)
    np.testing.assert_allclose(calibrated.sum(axis=1), 1)
    np.testing.assert_allclose(
        calibrated[:, PATCH_LEFT].sum(axis=1), left_score(calibrated)
    )
    assert values.weights.mean() == pytest.approx(1)
    np.testing.assert_allclose(detailed(calibrated).sum(axis=1), 1)
    x = np.zeros((len(raw), 8, 40))
    pilot = Pilot(
        np.arange(len(raw)), np.empty(0), left, sites, x, x, np.ones(len(x), dtype=bool)
    )
    result = evaluate(raw, pilot)
    score, confusion = result.metrics, result.confusion
    assert confusion.sum() == score["detailed"] == 33
    assert np.isfinite(list(score.values())).all()


def test_side_and_counts_comparison() -> None:
    """独立按真实部位人数计算留一对照，只对有细分记录者配对重抽。"""
    sites = np.r_[DETAILED, 0, 0, 0, 4, 6, 6, 9, -1, 12]
    left = (sites >= 0) & (sites < 6)
    n = len(sites)
    raw = np.random.default_rng(42).dirichlet(np.ones(48), n)
    waves = np.zeros((n, 8, 40))
    pilot = Pilot(
        np.arange(n), np.empty(0), left, sites, waves, waves, np.ones(n, bool)
    )
    result = evaluate(raw, pilot)
    score, confusion = result.metrics, result.confusion
    known = np.isin(sites, DETAILED)
    reference = []
    differences = []
    for i in np.flatnonzero(known):
        others = np.arange(n) != i
        parameters = fit(raw[others], left[others], sites[others])
        model = parameters.apply(raw[i : i + 1])[0]
        side_mass = model[PATCH_LEFT == left[i]].sum()
        # 目标部位去掉本人后再加一，恰好等于原始人数。分母只累计同侧细分部位。
        side_count = (known & others & (left == left[i])).sum()
        categories = ((DETAILED < 6) == left[i]).sum()
        target = side_mass * (sites == sites[i]).sum() / (side_count + categories)
        reference.append(-np.log(target))
        predicted = (
            model[PATCH_SITE == sites[i]].sum()
            / model[np.isin(PATCH_SITE, DETAILED)].sum()
        )
        differences.append(-np.log(predicted) - reference[-1])
    sampled = np.random.default_rng(0).choice(
        differences, size=(2000, len(differences))
    )
    expected = np.percentile(sampled.mean(axis=1), [2.5, 97.5])
    assert confusion.sum() == known.sum()
    assert score["bootstrap_samples"] == 2000
    assert score["site_side_counts"] == pytest.approx(np.mean(reference))
    assert score["site_difference"] == pytest.approx(np.mean(differences))
    np.testing.assert_allclose(
        [score["site_difference_ci95_low"], score["site_difference_ci95_high"]],
        expected,
    )


def test_candidates() -> None:
    """模拟代表库能准确找回输入本身，部位集合达到八成后立即截止。"""
    labels = np.repeat(np.arange(48), 2)
    wave = np.random.default_rng(2).normal(size=(96, 8, 40))
    examples = representatives(wave, labels)
    assert examples.shape == (48, 64, 8, 40)
    assert similarity(wave[2], examples)[0, 1].max() == pytest.approx(1.0)
    np.testing.assert_array_equal(region(np.array([0.3, 0.1, 0.6])), [2, 0])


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
