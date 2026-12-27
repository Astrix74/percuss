"""单独运行真实网格和试验分拍检查，缺文件时直接报错且不联网。"""

from pathlib import Path

import numpy as np
import pytest

from percuss.anatomy.heart import load_heart, prepare_heart
from percuss.anatomy.torso import load_torso
from percuss.data.fetch import HEARTS, verified
from percuss.data.pilot import read_pilot
from percuss.physics.activation import Activation, Tissue
from percuss.signal.prepare import duration

pytestmark = pytest.mark.realdata


@pytest.mark.parametrize("name", HEARTS)
def test_hearts(name: str) -> None:
    """全部二十七颗心脏的起点、纤维和腔面可用，实际激动能到达全图。"""
    data = Path("data")
    verified(data, "hearts", name + ".tar.gz")
    heart = load_heart(prepare_heart(data, Path("runs"), name))
    assert np.isfinite(heart.marks).all()
    assert set(heart.site) == set(range(15))
    assert np.array_equal(
        heart.right, ((heart.site >= 6) & (heart.site <= 12)) | (heart.site == 14)
    )
    graph = Activation(heart, Tissue())
    n = len(heart.nodes)
    i, j = graph.graph[n:, n:].nonzero()
    assert not np.any(heart.right[i] != heart.right[j])
    assert np.isfinite(graph.pace(np.array([0]))).all()


def test_torsos() -> None:
    """各躯干的电极应位于面心且胸导联中点对齐。"""
    anchor = load_torso(Path("data"), 0).anchor
    for index in range(26):
        torso = load_torso(Path("data"), index)
        assert torso.electrodes.shape == (9, 3)
        np.testing.assert_allclose(torso.anchor, anchor)
        for point in torso.electrodes:
            assert np.linalg.norm(torso.centers - point, axis=1).min() < 1e-8


def test_pilot() -> None:
    """核对第 6.1 节要求的分拍名单和真人宽度。"""
    pilot = read_pilot(Path("data"), Path("runs"))
    assert set(pilot.excluded) == {"708534", "793530", "852429", "907714"}
    assert (len(pilot.ids), pilot.left.sum(), pilot.has_sinus.sum()) == (80, 17, 80)
    groups = [pilot.ectopic[~pilot.left], pilot.ectopic[pilot.left], pilot.sinus]
    assert [np.median([duration(x) for x in group]) for group in groups] == [
        105,
        103,
        56,
    ]
