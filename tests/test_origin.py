"""用合成波形检查分层损失、逐人学习以及留出标签隔离。"""

import numpy as np
import pytest
import torch

from checks.origin.models import Regression
from checks.origin.scores import metrics
from percuss.infer.waves import Waves
from percuss.learn.data import Labels
from percuss.learn.network import Setting, loss, train
from percuss.learn.validation import Neural, evaluate, folds
from percuss.signal.beats import Windows


def synthetic() -> tuple[Waves, Labels, np.ndarray]:
    """每个部位在一条对应的导联出现明显脉冲，各人的背景噪声不同。"""
    site = np.tile(np.arange(11), 10)
    x = np.random.default_rng(12).normal(0, 0.03, (len(site), 16, 40))
    x[np.arange(len(site)), site, 14:22] += 2
    return (
        Waves.single(x.astype(np.float32)),
        Labels((site >= 5).astype(int), site),
        np.arange(len(site)) >= 22,
    )


def test_partial_gradient() -> None:
    """只标左右的行对两边的部位分数都没有梯度，已知部位只更新真侧。"""
    logits = torch.zeros(4, 13, requires_grad=True)
    loss(logits, torch.tensor([0, 1, 0, 1]), torch.tensor([-1, -1, 2, 9])).backward()
    grad = logits.grad
    assert grad is not None and (grad[:, :2] != 0).all()
    assert not grad[:2, 2:].any()
    assert grad[2, 2:7].any() and not grad[2, 7:].any()
    assert grad[3, 7:].any() and not grad[3, 2:7].any()


def test_learn_pulses() -> None:
    """测试者和训练者没有重叠，十一种脉冲都能识别。"""
    x, y, _ = synthetic()
    p = train(
        x, np.arange(88), y.take(np.arange(88)), np.arange(88, 110), Setting(0, 30), 42
    )
    np.testing.assert_array_equal(p.argmax(1), y.site[88:])
    np.testing.assert_allclose(p.sum(1), 1)


def test_holdout() -> None:
    """翻转外折全部标签，设置、两个温度、分界和概率都必须逐位一致。"""
    x, y, test = synthetic()
    fold = next(folds(test, 0))
    changed = y.take(np.arange(len(test)))
    changed.side[fold.test] = 1 - y.side[fold.test]
    changed.site[fold.test] = np.where(changed.side[fold.test], 7, 1)
    for a, b in fold.inner:
        assert not np.intersect1d(fold.train[a], fold.test).size
        assert test[fold.train[b]].all()
        assert not np.intersect1d(fold.train[b], fold.test).size
        assert np.isin(np.flatnonzero(~test), fold.train[a]).all()
    method = Neural(x, (Setting(0, 2), Setting(1, 2)), 2)
    a, b = (evaluate(method, v, fold) for v in (y, changed))
    assert a.settings == b.settings and a.threshold == b.threshold
    np.testing.assert_array_equal(a.prob, b.prob)


def test_amplitudes_and_averaging() -> None:
    """对数幅度与幅度比可以手算，多拍者的预测是每拍联合概率的平均。"""
    from percuss.infer.ensemble import Origin, joint, predict

    wave = np.ones((8, 125))
    pairs = [
        Windows(
            np.zeros((16, 40)), np.stack([k * wave for k in scales]), 2 * wave, False
        )
        for scales in ((1, 4), (3,))
    ]
    waves = Waves.multiple(pairs)
    np.testing.assert_allclose(
        np.exp(waves.amplitude), [[1, 0.5], [4, 2], [3, 1.5]], rtol=1e-6
    )
    np.testing.assert_array_equal(waves.offsets, [0, 2, 3])
    assert np.all(waves.x == 1)
    model = Origin(125, 2).eval()
    with torch.no_grad():
        p = joint(
            model(torch.from_numpy(waves.x), torch.from_numpy(waves.amplitude))
        ).numpy()
    np.testing.assert_allclose(
        predict(model, waves, np.arange(2)), np.stack([p[:2].mean(0), p[2]])
    )


def test_frequency_and_labels() -> None:
    """频率先按全部人判侧，再按同侧已知部位分配。未命名者没有部位票。"""
    from percuss.learn.data import Dataset

    pair = Windows(np.zeros((16, 40)), np.ones((1, 8, 125)), np.ones((8, 125)), False)
    site = np.tile([-1, 12, 4, 11], 20)
    data = Dataset.build(
        [pair] * len(site),
        np.tile([True, False, True, False], 20),
        site,
        np.arange(len(site)) >= 20,
    )
    y = data.labels
    np.testing.assert_array_equal(y.site[:4], [-1, -1, 3, 10])
    fold = next(folds(data.test, 1))
    p = evaluate(Regression(), y, fold).prob
    train = y.take(fold.train)
    left = ((train.side == 0).sum() + 1) / (len(train.side) + 2)
    np.testing.assert_allclose(p[:, :5].sum(1), left)
    np.testing.assert_allclose(
        p[:, 3], left * (1 + (train.site == 3).sum()) / (5 + (train.site == 3).sum())
    )


def test_paired_scores() -> None:
    """手算两种分法上的平均对数损失，区分先平均概率和先平均损失。"""
    y = Labels(np.tile([0, 1], 10), np.tile([0, 7, -1, 9], 5))
    side = np.repeat([[0.2, 0.8], [0.6, 0.4]], 20, axis=0)
    site = np.column_stack(
        (np.repeat(side[:, :1] / 5, 5, 1), np.repeat(side[:, 1:] / 6, 6, 1))
    )
    scores = metrics(
        {
            "side": side,
            "site": site,
            "threshold": np.full(40, 0.5),
            "fold": np.zeros(40, dtype=int),
        },
        y,
    )
    np.testing.assert_allclose(
        scores["loss"], scores["side_named"] + scores["conditional"]
    )
    np.testing.assert_allclose(
        scores["conditional"][0], (np.log(5) + 2 * np.log(6)) / 3
    )
    np.testing.assert_allclose(scores["side_loss"][0], -np.log(side).mean())
    assert scores["first"][0] == 2.5 and scores["auc"][0] == 0.5


def test_side_frequency_auc() -> None:
    """各折左右人数不同，只按训练者比例预测时，每个同折人对都应并列。"""
    side = np.repeat([0, 1], 25)
    y = Labels(side, side * 5)
    fold = np.array([np.random.default_rng(i).permutation(50) % 5 for i in range(5)])
    left = np.empty(fold.shape, dtype=float)
    for row, split in zip(left, fold, strict=True):
        for i in range(5):
            row[split == i] = (side[split != i] == 0).mean()
    assert (left[:, :25, None] > left[:, None, 25:]).mean() < 0.5
    prob = np.column_stack((left.ravel(), 1 - left.ravel()))
    site = np.column_stack(
        (np.repeat(prob[:, :1] / 5, 5, 1), np.repeat(prob[:, 1:] / 6, 6, 1))
    )
    values = {
        "side": prob,
        "site": site,
        "fold": fold.ravel(),
        "threshold": np.full(left.size, 0.5),
    }
    assert np.all(metrics(values, y)["auc"] == 0.5)


def test_choose_calibrated() -> None:
    """过度自信但可调温的一组，原始损失更高，调温后胜出。"""
    from unittest.mock import patch

    from percuss.infer.ensemble import combine

    waves, y, test = synthetic()
    fold = next(folds(test, 0))

    def answers(waves, people, labels, rows, option, seed, *extra):
        """第一组每五人错一人，第二组每三人错一人。"""
        wrong = rows % (5 if option.strength == 0 else 3) == 0
        claim = 0.999999 if option.strength == 0 else 0.65
        p = np.where((y.side[rows] == 0) ^ wrong, claim, 1 - claim)
        return combine(
            np.column_stack((p, 1 - p)),
            np.full((len(p), 5), 0.2),
            np.full((len(p), 6), 1 / 6),
        )

    with patch("percuss.learn.validation.train", side_effect=answers):
        result = evaluate(Neural(waves, (Setting(0, 30), Setting(1, 30)), 1), y, fold)
    assert result.settings[0] == 0


def test_ensemble_temperature() -> None:
    """每折第一份预测只算一次，最终用五份未调温概率的均值确定温度和分界。"""
    from unittest.mock import patch

    from percuss.infer.ensemble import calibrate
    from percuss.learn.validation import temperatures, threshold

    waves, y, test = synthetic()
    fold = next(folds(test, 0))
    rng = np.random.default_rng(71)
    sample = rng.dirichlet(np.ones(11), size=(5, len(test)))
    seen: dict[tuple[int, ...], int] = {}

    def answers(waves, people, labels, rows, option, seed, *extra):
        """用同一批预测的调用次数标记种子序号。"""
        key = tuple(rows)
        index = seen.get(key, 0)
        seen[key] = index + 1
        return sample[index, rows]

    with patch("percuss.learn.validation.train", side_effect=answers):
        result = evaluate(Neural(waves, (Setting(0, 30),), 5), y, fold)
    assert len(seen) == 6 and set(seen.values()) == {5}
    rows = fold.train[fold.validation]
    raw = sample[:, rows].mean(0)
    temps = temperatures(raw, y.take(rows))
    np.testing.assert_allclose(result.settings[2:4], temps)
    assert np.isclose(
        result.threshold,
        threshold(calibrate(raw, temps)[:, :5].sum(1), y.side[rows] == 0),
    )
    np.testing.assert_allclose(
        result.prob, calibrate(sample[:, fold.test].mean(0), temps)
    )


@pytest.mark.parametrize("n", [230, 267])
def test_batches_and_amplitude(n: int) -> None:
    """内外折都平均分四批，幅度只按训练者计算尺度，留出者的极端值不影响训练。"""
    from unittest.mock import patch

    from percuss.infer.ensemble import Origin

    x = np.zeros((n + 1, 16, 40), np.float32)
    amp = np.column_stack((np.arange(n + 1), np.ones(n + 1))).astype(np.float32)
    amp[-1] = 1e6
    waves = Waves(x, amp, np.arange(n + 2))
    y = Labels(np.arange(n) % 2, np.full(n, -1))
    observed = []
    forward = Origin.forward

    def record(model, x, a):
        """记录送进网络的批量和幅度，不改变预测。"""
        observed.append(a.detach().numpy())
        return forward(model, x, a)

    with patch.object(Origin, "forward", record):
        train(waves, np.arange(n), y, np.array([n]), Setting(0, 1), 45)
    sizes = list(map(len, observed[:-1]))
    assert len(sizes) == 4 and sum(sizes) == n and max(sizes) - min(sizes) <= 1
    values = np.concatenate(observed[:-1])
    np.testing.assert_allclose(values.mean(0), 0, atol=1e-6)
    np.testing.assert_allclose(values.std(0), [1, 0], atol=1e-6)
    assert np.isclose(
        observed[-1][0, 0], (1e6 - amp[:-1, 0].mean()) / amp[:-1, 0].std()
    )


def test_amplitude_train_only() -> None:
    """即使训练者拍数不同，每个人的统计权重也相同，留出者完全不参与。"""
    waves = Waves(
        np.zeros((4, 16, 125), np.float32),
        np.array([[2], [2], [4], [1000]], np.float32),
        np.array([0, 2, 3, 4]),
    )
    normalized = waves.standardized(np.arange(2))
    np.testing.assert_allclose(normalized.amplitude[:, 0], [-1, -1, 1, 997])
