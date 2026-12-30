"""用合成波形检查分层损失、逐人学习以及留出标签隔离。"""

import numpy as np
import torch

from checks.origin_models import Regression
from checks.origin_scores import metrics
from percuss.learn.data import Labels, Waves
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
    from percuss.learn.network import Origin, joint, predict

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
    scores = metrics({"side": side, "site": site, "threshold": np.full(40, 0.5)}, y)
    np.testing.assert_allclose(
        scores["loss"], scores["side_named"] + scores["conditional"]
    )
    np.testing.assert_allclose(
        scores["conditional"][0], (np.log(5) + 2 * np.log(6)) / 3
    )
    np.testing.assert_allclose(scores["side_loss"][0], -np.log(side).mean())
    assert scores["first"][0] == 2.5 and scores["auc"][0] == 0.5
