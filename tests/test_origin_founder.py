"""离线核对十二导联预处理、权重边界、输入选取和留出标签隔离。"""

from typing import cast

import numpy as np
import pytest
import torch
from scipy.signal import butter, filtfilt, iirnotch, medfilt
from torch import nn

from checks.origin.founder import install, preprocess
from checks.origin.transfer import FeatureChoice, raw_segments, repeated
from percuss.infer.ensemble import Origin
from percuss.infer.network import network
from percuss.infer.waves import Waves
from percuss.learn.data import Labels
from percuss.learn.network import Setting
from percuss.learn.validation import Neural, evaluate, folds


def test_author_filter() -> None:
    """用逐路滤波的独立计算核对整段的均值、标准差和导联顺序。"""
    x = np.random.default_rng(87).normal(size=(12, 5000))
    x[3] *= 10
    expected = []
    for lead in x:
        y = filtfilt(*iirnotch(50, 30, 500), lead)
        b, a = cast(
            tuple[np.ndarray, np.ndarray],
            butter(4, [0.67, 40], btype="bandpass", output="ba", fs=500),
        )
        y = filtfilt(b, a, y)
        expected.append(y - medfilt(y, 201))
    p = np.stack(expected)
    np.testing.assert_array_equal(
        preprocess(x), ((p - p.mean()) / (p.std() + 1e-8)).astype(np.float32)
    )


def test_strict_weights() -> None:
    """分类层可以不同，少一个计数器、多一层或形状不符都必须拒绝。"""
    model = nn.Sequential(nn.Conv1d(2, 4, 3), nn.BatchNorm1d(4))
    state = model.state_dict()
    install(model, {**state, "dense.weight": torch.ones(1)})
    for bad in (
        {k: v for k, v in state.items() if not k.endswith("tracked")},
        {**state, "extra": torch.ones(1)},
        {**state, "0.bias": torch.ones(3)},
    ):
        with pytest.raises(ValueError):
            install(model, bad)


def test_ten_seconds() -> None:
    """截取均匀的五次早搏，边缘循环补齐，重复中位拍在相邻周期间连续。"""
    t = np.arange(24000)
    x = np.tile(np.sin(2 * np.pi * t / 8000), (12, 1))
    centers = np.arange(0, 9000, 1000)
    segments = raw_segments(x, centers)
    assert segments.shape == (5, 12, 5000)
    np.testing.assert_allclose(
        segments[:, 0, 2500], np.sin(2 * np.pi * centers[::2] / 4000), atol=0.002
    )
    short = raw_segments(x[:, :8000], np.array([0]))
    assert short.shape == (1, 12, 5000)
    np.testing.assert_allclose(short[0, 0, 100:1000], short[0, 0, 2100:3000], atol=1e-5)
    wave = repeated(x[:, :460])
    assert wave.shape == (12, 5000)
    np.testing.assert_allclose(wave[:, :500], wave[:, -500:])


def test_starting_weights() -> None:
    """迁移后直至 192 维的隐层输出与原网络完全相同，输出层仍有十三列。"""
    source = network().eval()
    x = torch.randn(5, 16, 40)
    target = Origin(40, 0, source.state_dict()).eval()
    with torch.no_grad():
        expected = source[:-1](x)
        actual = target.head[:-1](target.body(x).flatten(1))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert target(x, torch.zeros(5, 0)).shape == (5, 13)


def test_transfer_holdout() -> None:
    """四项候选在留出标签变化后，内折选择、分界和概率保持不变。"""
    torch.set_num_threads(1)
    rng = np.random.default_rng(121)
    n = 77
    site = np.arange(n) % 11
    y = Labels((site >= 5).astype(int), site)
    x = Waves.single(rng.normal(size=(n, 16, 40)).astype(np.float32))
    long = Waves(
        rng.normal(size=(2 * n, 16, 125)).astype(np.float32),
        rng.normal(size=(2 * n, 2)).astype(np.float32),
        np.arange(0, n * 2 + 1, 2),
    )
    fold = next(folds(np.arange(n) >= 22, 3))
    different = y.take(np.arange(n))
    different.side[fold.test] = 1 - y.side[fold.test]
    different.site[fold.test] = np.where(different.side[fold.test], 5, 0)
    settings = (Setting(2, 2, 0.002), Setting(2, 2, 0.0002))
    for method in (
        Neural(x, settings, 2),
        Neural(long, settings, 2),
        Neural(x, settings, 2, tuple(network().state_dict() for _ in range(2))),
        FeatureChoice([rng.normal(size=(n, 2, 5))]),
    ):
        first, second = [evaluate(method, v, fold) for v in (y, different)]
        assert first.settings == second.settings and first.threshold == second.threshold
        np.testing.assert_array_equal(first.prob, second.prob)


def test_feature_order() -> None:
    """三人的片段数不同，结果第一维必须按人排列，真实片段不混入中位拍。"""
    from checks.origin.transfer import extract

    x = np.arange(18, dtype=np.float32).reshape(9, 2)
    actual = extract(nn.Identity(), x, np.array([0, 2, 5, 9]))
    assert actual.shape == (3, 2, 2)
    np.testing.assert_array_equal(actual[:, 0], x[[0, 2, 5]])
    np.testing.assert_array_equal(
        actual[:, 1], np.stack([x[1], x[3:5].mean(0), x[6:].mean(0)])
    )
