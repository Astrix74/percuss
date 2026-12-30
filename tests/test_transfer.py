"""用手算分布、小型交叉模拟和伪造输入核对迁移诊断与运行锁。"""

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t

from checks import transfer as tr
from checks.transfer_lock import check_files, digests
from checks.transfer_run import predict_shuffled, verify_old
from percuss.bench.grading import grade


def test_chain_and_zeros() -> None:
    """同侧归一只用本卷。零真侧不能给未平滑的条件概率。"""
    p = np.zeros((3, 11))
    p[0, [0, 1, 5]] = [0.1, 0.3, 0.6]
    p[1, 5] = 1
    p[2, [0, 5]] = [0.3, 0.7]
    y = np.array([0, 0, 6])
    z = tr.losses(y, p)
    np.testing.assert_allclose(z[0], np.log([10, 2.5, 4]), rtol=0, atol=5e-14)
    assert z[1, 2] == pytest.approx(math.log(5), abs=1e-13)
    np.testing.assert_allclose(z[:, 0], z[:, 1:].sum(1), atol=1e-13)
    official = grade("site11", y, p, probability=True)["log_loss"]
    assert abs(official - z[:, 0].mean()) < 2e-14
    assert abs(z[1, 0] - (-math.log(1e-15) + math.log(5))) > 1


def test_refuse_unidentifiable() -> None:
    """选择性作答、标签答卷、非法输入和缺类不能给出原目标的差距。"""
    y = np.arange(11)
    p = np.ones((11, 11)) / 11
    for bad in (np.zeros_like(p), p * 0.9, p * np.nan, -p, p[:, :10]):
        with pytest.raises(ValueError):
            tr.losses(y, bad)
    with pytest.raises(ValueError):
        tr.losses(y, p, kind="label")
    for invalid in [y - 1, y + 1, y.astype(float), y[1:]]:
        with pytest.raises(ValueError):
            tr.losses(invalid, p)
    with pytest.raises(ValueError):
        tr.class_means(y[1:], p[1:])
    with pytest.raises(ValueError):
        tr.interval(np.array([[1.0]]), np.array([0]))


def test_side_only_and_score_shift() -> None:
    """知道侧别时同侧没有排名信息。独立标量公式验证极小概率。"""
    rng = np.random.default_rng(311)
    y = np.arange(11)
    same = (y[:, None] < 5) == (y < 5)
    k = np.where(y < 5, 5, 6)
    p = np.where(same, 0.8 / k[:, None], 0.2 / (11 - k[:, None]))
    z = tr.losses(y, p)
    np.testing.assert_allclose(z[:, 2], np.log(k), atol=2e-14)
    np.testing.assert_allclose(z[:, 1], -np.log(0.8), atol=2e-14)
    raw = rng.dirichlet([0.08] * 11, 11)
    audit = tr.score_metrics(y, raw)
    assert abs(audit["delta_official"]) < 1e-12
    for j, row in enumerate(raw):
        q = [max(float(a), 1e-15) for a in row]
        mass = math.fsum(q[:5] if j < 5 else q[5:])
        expected = [
            -math.log(q[j] / sum(q)),
            -math.log(mass / sum(q)),
            -math.log(q[j] / mass),
        ]
        np.testing.assert_allclose(tr.losses(y, raw)[j], expected, rtol=0, atol=2e-12)


def test_strata_variance_and_bootstrap() -> None:
    """两名病人的均值方差为一。独立的两域方差相加，域内按人配对。"""
    x = np.array([[0.5], [1.5]])
    v = tr.interval(x, np.zeros(2, int))
    assert v[0]["estimate"] == 2 and v[0]["se"] == 1
    assert v[0]["lo"] == pytest.approx(2 - t.ppf(0.975, 1))
    assert tr.interval(np.r_[x, -x], np.repeat([0, 1], 2))[0]["se"] == pytest.approx(
        math.sqrt(2)
    )
    doubled = np.repeat(x / 2, 2, axis=0)
    np.testing.assert_allclose(tr.collapse(doubled, np.repeat([0, 1], 2)), x)
    assert tr.interval(doubled, np.zeros(4, int))[0]["se"] ** 2 == pytest.approx(1 / 3)
    out = tr.bootstrap(np.column_stack([x, x]), np.zeros(2, int), 1000, 20)
    assert out.shape == (1000, 2)
    assert set(out[:, 0]) == {1.0, 2.0, 3.0}
    assert np.array_equal(out[:, 0], out[:, 1])


def test_fixed_mix_and_decomposition() -> None:
    """只有构成变化时标准化消除差距，替换评价对象会改变估计目标。"""
    y = np.repeat(np.arange(11), np.arange(2, 13))
    ys = np.tile(np.repeat(np.arange(11), 2), 4)
    simulated = np.repeat(np.arange(4), 22)
    anatomy = np.repeat([0, 1], 2)
    losses = np.column_stack([np.arange(11) + 3.0, np.ones(11), np.arange(11) + 2.0])
    r = np.bincount(y) / len(y)
    a, groups = tr.contributions(y, losses[y], ys, losses[ys], simulated, anatomy, r)
    v = dict(zip(tr.COLUMNS, a.sum(0), strict=True))
    assert len(groups) == len(y) + 4
    assert v["gap_T"] == pytest.approx(0, abs=1e-11)
    assert v["composition"] == pytest.approx(v["raw_gap"])
    assert v["dominance"] == pytest.approx(-v["raw_gap"])
    assert v["raw_gap"] > 0
    with pytest.raises(ValueError):
        tr.contributions(y, losses[y], ys, losses[ys], simulated, anatomy, r * 2)
    with pytest.raises(ValueError):
        tr.contributions(y, losses[y], ys, losses[ys], simulated, anatomy[:-1], r)
    shifted = losses.copy()
    shifted[:, [0, 2]] += 2
    a, _ = tr.contributions(y, shifted[y], ys, losses[ys], simulated, anatomy, r)
    v = dict(zip(tr.COLUMNS, a.sum(0), strict=True))
    assert v["gap_W"] == pytest.approx(2)
    assert v["dominance"] == pytest.approx(4 - v["raw_gap"])


def test_blind_input_and_historical_gate() -> None:
    """预测函数看不到提问顺序和真值，归位后逐项对照，拒收旧成绩漂移。"""
    x = np.arange(11 * 320).reshape(11, 8, 40)
    called = []

    def model(waves: np.ndarray) -> np.ndarray:
        """无状态虚构模型，每行只依赖自己的波形。"""
        called.append(waves.copy())
        return np.eye(11)[waves[:, 0, 0] // 320]

    p = predict_shuffled(model, x, 43)
    assert not np.array_equal(called[0], x)
    assert np.array_equal(p, np.eye(11))
    scores = grade("site11", np.arange(11), p, probability=True)
    verify_old(scores, scores)
    with pytest.raises(ValueError):
        verify_old(scores, {**scores, "correct": 10})
    with pytest.raises(ValueError):
        verify_old(scores, {**scores, "log_loss": 0.00002})


def test_lock_guard(tmp_path: Path) -> None:
    """代码或输入变一个字节就拒绝执行。"""
    f = tmp_path / "example.txt"
    f.write_text("a")
    locked = digests([f])
    check_files(locked)
    f.write_text("A")
    with pytest.raises(ValueError):
        check_files(locked)
    f.unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        check_files(locked)


def test_synthetic_training_and_permutation() -> None:
    """仅改变无标签输入的次序，不能改变归位后的预测。"""
    import torch

    from checks.bench.site_models import fit_cnn
    from checks.transfer_run import fit_single, zero_normal
    from percuss.infer.network import probabilities

    torch.set_num_threads(1)
    x = np.random.default_rng(77).normal(size=(22, 8, 40)).astype(np.float32)
    y = np.tile(np.arange(11), 2)
    ref = fit_cnn(x, y)(x)
    model, curve = fit_single(x, y, 10)
    assert len(curve) == 10
    assert np.array_equal(probabilities(model, zero_normal(x)), ref)
    a = predict_shuffled(lambda w: probabilities(model, zero_normal(w)), x, 19)
    b = predict_shuffled(lambda w: probabilities(model, zero_normal(w)), x, 37)
    np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-6)
    with pytest.raises(ValueError):
        fit_single(x, y * 0, 10)


def test_truth_oracle() -> None:
    """标量独立构造和批量分解必须逐项一致。"""
    from checks.transfer_truth import states

    for scenario in range(1, 10):
        for clinical in (False, True):
            z = states(scenario, clinical)
            assert z.shape == (2, 11, 3)
            np.testing.assert_allclose(z[:, :, 0], z[:, :, 1:].sum(-1), atol=1e-12)
