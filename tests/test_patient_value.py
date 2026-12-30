"""检查学习曲线的拟合、分组、换算和对照，全部使用人工数据。"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from checks.patients import value as pv
from checks.patients.groups import log_scores
from checks.patients.recheck import relearn
from percuss.learn import linear
from percuss.learn.features import formula


def people(
    signal: float, wave: float, seed: int = 0, n: int = 150, k: int = 3
) -> pv.Group:
    """网络答案和波形各带多少真实信息由两个系数决定。"""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    truth = np.eye(k)[y] - 1 / k
    x = rng.normal(size=(n, 30))
    x[:, :k] += wave * truth
    s = signal * truth + rng.normal(size=(n, k))
    return pv.Group(y, np.arange(n) >= 50, {"virtual": s}, {"wave": x})


def test_fit_is_the_optimum() -> None:
    """从最优解向任何方向移动，目标都不会变小。"""
    group = people(1, 1)
    y, k = group.y, 3
    basis = linear.Basis.of(group.features["wave"])
    s, z = group.scores["virtual"], basis.apply(group.features["wave"])
    offset = linear.frequency(y, k)
    h, b, w = linear.fit(y, offset, s, z, 30.0, 10.0)
    assert w is not None

    def value(h: float, b: np.ndarray, w: np.ndarray) -> float:
        """按方案的公式重新计算目标。"""
        logits = offset + b + h * s + z @ w
        logits = logits - np.log(np.exp(logits).sum(1, keepdims=True))
        data = -logits[np.arange(len(y)), y].sum()
        return data + 0.5 * (10 * h * h + b @ b) + 15.0 * (w**2).sum()

    best = value(h, b, w)
    rng = np.random.default_rng(1)
    for _ in range(50):
        d = 1e-2 * rng.normal(size=1 + b.size + w.size)
        moved = value(h + d[0], b + d[1 : k + 1], w + d[k + 1 :].reshape(w.shape))
        assert moved >= best - 1e-6


def test_closed_terms_leave_frequency() -> None:
    """两项都关闭时只剩人数加一的比例，有害的网络答案系数为零。"""
    y = np.array([0, 0, 1])
    offset = linear.frequency(y, 3)
    np.testing.assert_allclose(np.exp(offset), [3 / 6, 2 / 6, 1 / 6])
    assert linear.fit(y, offset, None, np.ones((3, 1)), np.inf)[2] is None
    wrong = -10 * np.eye(3)[y]
    assert linear.fit(y, offset, wrong, None, np.inf)[0] == 0
    assert linear.fit(y, offset, -wrong, None, np.inf, np.inf)[0] == 0


def test_score_units_do_not_matter() -> None:
    """网络分数整体放大一百倍，给考试者的概率不变。"""
    group = people(1, 1)
    large = replace(group, scores={"virtual": 100 * group.scores["virtual"]})
    train, test = np.arange(40), np.arange(60, 90)
    for name in ("virtual", "both"):
        np.testing.assert_allclose(
            pv.learn(group, pv.ARMS[name], train, test),
            pv.learn(large, pv.ARMS[name], train, test),
            atol=1e-6,
        )


def test_missing_site_stays_finite() -> None:
    """十二个人没有抽到某个部位时，考到它也只有有限的损失。"""
    group = people(1, 1)
    train = np.flatnonzero(group.y < 2)[:12]
    absent = np.flatnonzero(group.y == 2)
    for arm in pv.ARMS.values():
        if arm.score != "shuffled":
            p = pv.learn(group, arm, train, absent)
            assert np.all(-p[:, 2] < 6)
            np.testing.assert_allclose(np.exp(p).sum(1), 1)


def test_exam_labels_are_hidden() -> None:
    """改掉考试者的标签，给他们的概率逐位不变。"""
    group = people(1, 1)
    train, test = np.arange(60), np.arange(60, 90)
    y = group.y.copy()
    y[test] = (y[test] + 1) % 3
    other = replace(group, y=y)
    for arm in (pv.ARMS["both"], pv.ARMS["real"]):
        assert np.array_equal(
            pv.learn(group, arm, train, test), pv.learn(other, arm, train, test)
        )


@pytest.mark.parametrize("signal", [1.0, -3.0])
@pytest.mark.parametrize("name", ["real", "virtual", "both"])
def test_two_solvers_agree(name: str, signal: float) -> None:
    """两套求解给同一批人相同的损失，包括信息全部关闭和网络答案有害的情形。"""
    group = people(signal, 0.5)
    rng = np.random.default_rng(3)
    order = rng.permutation(len(group.y))
    train, test = order[:12], order[-30:]
    p = pv.learn(group, pv.ARMS[name], train, test)
    first = -p[np.arange(len(test)), group.y[test]]
    second = relearn(group, pv.ARMS[name], train, test)
    np.testing.assert_allclose(first, second, atol=1e-3)


def test_shuffle_keeps_groups_apart() -> None:
    """打乱只在学习者或考试者内部进行，每行答案保持完整。"""
    group = people(1, 1)
    mixed = pv.shuffled(group, np.random.default_rng(0)).scores["shuffled"]
    for part in (group.test, ~group.test):
        old = group.scores["virtual"][part]
        assert not np.array_equal(old, mixed[part])
        assert np.array_equal(np.sort(old[:, 0]), np.sort(mixed[part][:, 0]))


def test_equivalent_by_hand() -> None:
    """人数按对数插值，回升的一段不影响换算，超出两端不外推。"""
    sizes = np.array([10.0, 40, 160])
    curve = np.array([2.0, 1.0, 0.5])
    assert pv.equivalent(sizes, curve, 1.5) == pytest.approx(20)
    assert pv.equivalent(sizes, curve, 0.75) == pytest.approx(80)
    assert pv.equivalent(sizes, curve, 2.0) == 10
    assert np.isinf(pv.equivalent(sizes, curve, 0.4))
    assert pv.equivalent(sizes, curve, 3.0) == 0
    assert pv.equivalent(sizes, np.array([2.0, 1.0, 1.2]), 1.5) == pytest.approx(20)
    assert pv.label(np.inf, sizes) == ">160"
    assert pv.label(0.0, sizes) == "<10"


def test_known_benefit_and_no_false_benefit(monkeypatch: pytest.MonkeyPatch) -> None:
    """有用的网络答案带来好处，打乱后好处消失。"""
    monkeypatch.setattr(pv, "REPEATS", 2)
    monkeypatch.setattr(pv, "DRAWS", 200)
    result = pv.measure(people(3, 0.8), pv.ARMS, (12, 50, 100), 1)
    assert result["primary"]["helps"]
    assert result["people"] == 100
    row = next(r for r in result["curve"] if r["n"] == 50)["arms"]
    assert abs(row["shuffled"]["over_real"]) < 0.1 < row["both"]["over_real"]


def test_scores_and_formula() -> None:
    """极小概率得到有限分数，公式在原文阈值处不偏向任何一侧。"""
    s = log_scores(np.array([[0.0, 1.0], [0.5, 0.5]]))
    assert np.isfinite(s).all()
    np.testing.assert_allclose(s[1], 0, atol=1e-12)
    x = np.zeros((3, 16, 40))
    x[:, 3, 0] = [-1.5, -0.5, -1]
    x[:, 4, 0] = [1, 1, 0]
    f = formula(x)
    assert f[0, 0] == pytest.approx(0)
    assert f[1, 0] > 0 > f[2, 0]


def test_published_result_follows_the_rule() -> None:
    """公布的结论与区间一致，汇总里没有逐人的数组。"""
    path = Path(__file__).resolve().parents[1] / "docs/research/patient-value.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for task, people in (("site", 151), ("side", 234)):
        result = data[task]
        main = result["primary"]
        assert (result["people"], main["n"]) == (people, pv.PRIMARY)
        assert main["helps"] == (main["ci"][0] > 0)
        assert main["below_50_more_real"] == (
            main["ci"][1] < main["gain_of_50_more_real"]
        )

    def longest(value: object) -> int:
        """最长的一个列表有多少项。"""
        if isinstance(value, dict):
            return max(map(longest, value.values()), default=0)
        if isinstance(value, list):
            return max([len(value), *map(longest, value)])
        return 0

    assert longest(data) <= 6
