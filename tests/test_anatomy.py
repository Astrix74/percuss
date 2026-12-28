"""检查各临床部位的分块与命名边界。"""

import numpy as np

from percuss.anatomy.sites import (
    COUNTS,
    PATCH_SITE,
    fit_centers,
    patches,
    sites,
)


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
