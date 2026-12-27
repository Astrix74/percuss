"""用离线小样本检查错的世界、按人配对区间和模型输入。"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from percuss.anatomy.patient import Pose
from percuss.anatomy.sites import sites
from percuss.anatomy.torso import Torso
from percuss.audit import mismatch as m
from percuss.audit import worlds as w
from percuss.infer.network import augment


def test_strict_zero_and_paths(tmp_path: Path) -> None:
    """相邻浮点值和符号不同的零都应阻断检查，模型目录不得与正式权重混写。"""
    a = np.zeros(2, np.float32)
    w.require_identical(a, a.copy(), 0)
    for value in (-0.0, np.nextafter(np.float32(0), np.float32(1))):
        b = a.copy()
        b[0] = value
        with pytest.raises(ValueError, match="逐位"):
            w.require_identical(a, b, 0)
    fold = w.Fold(0, tmp_path / "existing", a, a, a)
    root = w.audit_root(tmp_path)
    assert m.weight_path(root, fold, "x2") == fold.weight
    assert all(
        m.weight_path(root, fold, k).is_relative_to(root)
        for k in m.TRAINING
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


def test_names_only_right() -> None:
    """零偏移保持全部标签，右侧旋转不能影响左室或节点坐标。"""
    ring = np.array([[1.0, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    aortic = ring + [0, 6, 0]
    nodes = np.array([[1.0, 1, -3], [-1, 1, -3], [1, 4, -4], [1.0, 1, -17]])
    right = np.array([True, True, False, True])
    args = (nodes, right, np.zeros(4), aortic, ring)
    orig = sites(*args)
    np.testing.assert_array_equal(sites(*args, right_angle=0), orig)
    turned = sites(*args, right_angle=60)
    assert np.any(turned[right] != orig[right])
    np.testing.assert_array_equal(turned[~right], orig[~right])


def test_sample_and_auc() -> None:
    """重抽病人时保留每个病人的全部心跳，和展开后的逐次计算对照，并列各半。"""
    a = m.weights(6, 20)
    assert (a.sum(1) == 6).all()
    person = np.repeat(np.arange(6), 4)
    sample = m.Sample(a, person)
    y = np.tile([True, False, False, True], 6)
    v = np.arange(24) % 5
    score = sample.auc(y, v)
    avg = sample.mean(v)
    for i, wt in enumerate(a):
        ix = np.repeat(np.arange(len(v)), wt[person].astype(int))
        assert score[i] == pytest.approx(roc_auc_score(y[ix], v[ix]))
        assert avg[i] == pytest.approx(v[ix].mean())
    np.testing.assert_array_equal(sample.auc(y, np.ones(len(y))), 0.5)


def test_medians() -> None:
    """向量中位数必须与逐次展开重抽相同，覆盖重复值、偶数、零权重和极端重抽。"""
    x = np.random.default_rng(3).integers(-8, 9, (20, 2, 18))
    counts = m.weights(20, 12)
    counts[-1] = 0
    counts[-1, -1] = 20
    expected = np.stack(
        [np.median(np.repeat(x, w.astype(int), axis=0), axis=0) for w in counts]
    )
    np.testing.assert_array_equal(m.medians(x, counts), expected)
    np.testing.assert_array_equal(m.medians(x, counts / 20), expected)


def test_nearest_and_wrong_side() -> None:
    """逐拍相关只在传入的训练库检索，自信错分母为对应真实侧。"""
    waves = np.random.default_rng(8).normal(size=(4, 8, 40)).astype(np.float32)
    corr, index = m.closest(waves[[2, 0]] * 3 + 2, m.unit(waves))
    np.testing.assert_array_equal(index, [2, 0])
    np.testing.assert_allclose(corr, 1, atol=2e-6)
    s = m.Sample(m.weights(4, 20), np.arange(4))
    side = m.side_metrics(
        s, np.array([0.2, 0.7, 0.8, 0.9]), np.array([True, True, False, False])
    )
    assert side["wrong_left"][0] == 0.5
    assert side["wrong_right"][0] == 1.0
    assert side["size"][0] == 1.25
    assert side["cover"][0] == 0.25


def test_augment_levels() -> None:
    """3 倍沿用非零档的随机抽样序列，0、1、2 倍的既有行为另有逐位存档复核。"""
    x = torch.ones(40, 16, 40)
    torch.manual_seed(102)
    a = augment(x, 2, True)
    expected = torch.get_rng_state()
    torch.manual_seed(102)
    b = augment(x, 3, True)
    assert not torch.equal(a, b)
    assert torch.equal(torch.get_rng_state(), expected)
    assert torch.count_nonzero(augment(x, 3, False)[:, 8:]) == 0
    with pytest.raises(ValueError):
        augment(x, 4, True)
