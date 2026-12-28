"""在本地公开网格上检查心脏连通性和电极位置。"""

from pathlib import Path

import numpy as np
import pytest

from percuss.anatomy.heart import load_heart, prepare_heart
from percuss.anatomy.torso import load_torso
from percuss.physics.activation import Activation, Tissue
from percuss.sources import HEARTS, verified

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
