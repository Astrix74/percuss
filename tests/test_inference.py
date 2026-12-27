"""不用真人数据，核验分块、双重留出、缺拍、校准以及训练断点。"""

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from percuss.anatomy.sites import (
    COUNTS,
    DETAILED,
    PATCH_LEFT,
    PATCH_SITE,
    fit_centers,
    patches,
)
from percuss.data.pilot import Pilot
from percuss.infer import network
from percuss.infer.calibrate import detailed, evaluate, fit, left_score
from percuss.infer.library import Library, assignments, split_cases
from percuss.infer.locate import region, representatives, similarity
from percuss.infer.training import training_labels


def test_folds() -> None:
    """五百位考试病人均来自未见过的 CT 心脏及躯干。"""
    cases = assignments(3000)
    hearts = np.array([case.heart for case in cases])
    torsos = np.array([case.torso for case in cases])
    assert len(np.unique(hearts)) == 27 and len(np.unique(torsos)) == 26
    seen = []
    for fold in range(5):
        training, exam = split_cases(hearts, torsos, fold)
        assert set(hearts[training]).isdisjoint(hearts[exam])
        assert set(torsos[training]).isdisjoint(torsos[exam])
        assert len(set(hearts[exam])) == 4 and len(set(torsos[exam])) == 5
        assert (
            all(name.startswith("ct") for name in hearts[exam])
            and 0 not in torsos[exam]
        )
        seen.extend(exam.tolist())
    assert len(set(seen)) == 500 and (hearts[seen] == "ct20").sum() == 25
    expanded = assignments(4500)
    assert expanded[:3000] == cases
    hearts = np.array([case.heart for case in expanded])
    torsos = np.array([case.torso for case in expanded])
    for fold in range(5):
        training, exam = split_cases(hearts, torsos, fold)
        np.testing.assert_array_equal(exam, seen[fold * 100 : (fold + 1) * 100])
        assert set(hearts[training]).isdisjoint(hearts[exam])
        assert set(torsos[training]).isdisjoint(torsos[exam])


def test_atlas() -> None:
    """两个相近的合成心脏应分到相同的块，任何分块都不跨越临床部位。"""
    rng = np.random.default_rng(9)
    nodes = np.repeat(
        np.arange(48)[:, None] * np.array([[5.0, 0.0, 0.0]]), 6, axis=0
    ) + rng.normal(0, 0.1, (288, 3))
    labels = np.repeat(PATCH_SITE, 6)
    centers = fit_centers(nodes, labels)
    first = patches(nodes, labels, centers)
    second = patches(nodes + 0.01, labels, centers)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(PATCH_SITE[first], labels)
    assert len(np.unique(first)) == sum(COUNTS) == 48


def test_rotated_heart(tmp_path: Path) -> None:
    """转动整颗合成心脏后，训练中心、考试位置和每个节点的分块都应不变。"""
    rng = np.random.default_rng(76)
    nodes = np.repeat(rng.normal(size=(48, 3)) * 30, 6, axis=0)
    nodes += rng.normal(size=nodes.shape) * 0.2
    site = np.repeat(PATCH_SITE, 6)
    marks = rng.normal(size=(5, 3)) * 12
    folder = tmp_path / "hearts"
    folder.mkdir()
    origins = []
    for name, rotation in (
        ("average", np.eye(3)),
        ("other", Rotation.random(rng=rng).as_matrix()),
    ):
        moved = nodes @ rotation.T
        valves = marks @ rotation.T
        np.savez(folder / f"{name}.npz", nodes=moved, marks=valves, site=site)
        origins.append(moved - valves[0])
    library = Library(
        np.empty(0),
        np.empty(0),
        np.stack(origins),
        np.stack([site, site]),
        np.array(["average", "other"]),
        np.array([0, 1]),
    )
    reference = fit_centers(nodes - marks[0], site)
    for index in (0, 1):
        centers, labels, positions = training_labels(
            tmp_path, library, np.array([index]), tmp_path / f"fold-{index}.npz"
        )
        np.testing.assert_array_equal(labels[0], labels[1])
        np.testing.assert_allclose(centers, reference, atol=1e-10)
        np.testing.assert_allclose(positions[1], nodes - marks[0], atol=1e-10)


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


def test_augmentation() -> None:
    """模拟器误差和测量误差都不能给缺失的正常心跳填入伪信号。"""
    torch.manual_seed(12)
    for level in (0, 1, 2):
        result = network.augment(torch.ones(100, 16, 40), level, False)
        assert torch.count_nonzero(result[:, 8:]) == 0
        paired = network.augment(torch.ones(100, 16, 40), level, True)
        removed = (paired[:, 8:] == 0).all(dim=2).all(dim=1).sum()
        assert 0 < removed < 100


def test_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """模拟第三轮结束时退出，断点续训和从头跑完的所有参数应逐位相同。"""
    x = np.random.default_rng(14).normal(size=(32, 16, 40)).astype(np.float32)
    labels = np.arange(32)
    reference = network.train(x, labels, 3, 1, True, tmp_path / "all.safetensors")
    checkpoint = network.checkpoint

    def interrupt(*args) -> None:
        """将一次中断安排在完整的断点文件落盘后。"""
        checkpoint(*args)
        if args[-1] == 3:
            raise InterruptedError

    with monkeypatch.context() as context:
        context.setattr(network, "checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            network.train(x, labels, 3, 1, True, tmp_path / "resume.safetensors")
    resumed = network.train(x, labels, 3, 1, True, tmp_path / "resume.safetensors")
    for key, value in reference.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[key])
