"""用人工分布验证熵、留出、调温梯度和按人计算的新增检出。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import softmax

from percuss.audit import alarm, signals, temperature
from percuss.metrics.bootstrap import Sample, weights


def test_disagreement_and_seeds(tmp_path: Path) -> None:
    """五份相同的回答没有分歧，彼此排斥且等权时分歧为 log 5。"""
    p = np.eye(11)[:5, None, :]
    np.testing.assert_allclose(signals.disagreement(p), np.log(5), atol=1e-10)
    np.testing.assert_allclose(
        signals.disagreement(np.repeat(p[:1], 5, 0)), 0, atol=1e-12
    )
    assert list(signals.seed_files(tmp_path, 4)) == [240, 241, 242, 243]


def test_gradient() -> None:
    """中心差分独立核对温度系数和不参与惩罚的常数项，包括截断的行。"""
    rng = np.random.default_rng(8)
    p = np.log(softmax(rng.normal(size=(30, 11)), axis=1))
    x = rng.normal(size=(30, 6))
    y = rng.integers(0, 11, 30)
    x[:2, 0] = [-100, 100]
    v = np.array([0.3, 0.1, 0.12, -0.3, 0.01, 0.02, -0.05])
    _, grad = temperature.objective(v, p, y, x)

    def f(b: np.ndarray) -> float:
        """直接用概率的 1/T 次方归一，独立于实现中的 softmax。"""
        t = np.exp(np.clip(b[0] + x @ b[1:], -2, 3))
        q = np.exp(p) ** (1 / t[:, None])
        q /= q.sum(1, keepdims=True)
        return float(
            -np.log(q[np.arange(len(y)), y] + 1e-12).mean() + 0.001 * (b[1:] ** 2).sum()
        )

    num = np.array([(f(v + d) - f(v - d)) / 2e-6 for d in np.eye(len(v)) * 1e-6])
    np.testing.assert_allclose(grad, num, atol=1e-8)


def test_temperature_convergence(monkeypatch: pytest.MonkeyPatch) -> None:
    """已知二分类真概率为 0.75，给平方后归一的概率，应拟合回 T=2。"""
    p = np.tile([0.9, 0.1], (100, 1))
    y = np.repeat([0, 1], [75, 25])
    x = np.empty((100, 0))
    c = temperature.fit(p, y, x)
    assert np.exp(c["coefficients"][0]) == pytest.approx(2, abs=1e-5)
    failed = SimpleNamespace(success=False, jac=np.ones(1), message="未收敛")
    monkeypatch.setattr(temperature, "minimize", lambda *args, **kwargs: failed)
    with pytest.raises(ArithmeticError):
        temperature.fit(p, y, x)


def test_leave_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """把考试折的信号改成极大值，标准化、门槛和拟合都不得受它影响。"""
    n = 12
    rng = np.random.default_rng(10)
    signals = rng.normal(size=(n, 6))
    signals[:4] = 1e8
    obs = temperature.Observations(
        np.full((n, 11), 1 / 11),
        signals,
        np.zeros(n, int),
        np.repeat([0, 1, 2], 4),
        np.ones(n, bool),
        np.ones(n),
    )

    def inspect_fit(p: np.ndarray, y: np.ndarray, x: np.ndarray) -> dict:
        """同时检查训练心跳数和标准化。"""
        assert len(y) % 7 == 0 and len(p) == len(y) and np.all(abs(x) < 5)
        return {"coefficients": [0.0] * (x.shape[1] + 1)}

    monkeypatch.setattr(temperature, "fit", inspect_fit)
    obs.site[-1] = 13
    model = temperature.learn({k: obs for k in temperature.training_worlds("all")}, 0)
    np.testing.assert_allclose(
        model["threshold"], np.quantile(signals[4:-1], 0.95, axis=0)
    )
    np.testing.assert_allclose(
        model["side_threshold"], np.quantile(signals[4:], 0.95, axis=0)
    )
    np.testing.assert_allclose(model["mean"], signals[4:-1].mean(0))
    group = model["fits"]["layer"]
    assert len(group["confidence"]["coefficients"]) == 2
    assert len(group["signals"]["coefficients"]) == 7
    assert not set(group["worlds"]) & {
        "entry7",
        "entry9",
        "no_entry",
        "cut",
        "mix3",
        "all6",
        "name+30",
    }
    assert "base" in group["worlds"] and "v25" in group["worlds"]


def test_additional_detection() -> None:
    """另一信号补抓一个也漏掉一个，检出率净差应为零。"""
    sample = Sample(weights(3, 50), np.repeat(np.arange(3), 2))
    bad = np.tile([True, False], 3)
    s = np.zeros((6, 6))
    s[0, 0] = 1
    s[2, 1] = 1
    s[1, 1] = 1
    result = alarm.detect(sample, bad, s, np.full_like(s, 0.5))["signals"][
        "disagreement"
    ]
    for k in ("additional", "missed_vs_entropy", "caught", "false_positive"):
        assert result[k]["estimate"] == pytest.approx(1 / 3)
    assert result["caught_minus_entropy"]["estimate"] == 0
