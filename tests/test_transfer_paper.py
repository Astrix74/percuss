"""用合成混淆计数验证发表成绩的独立复算。"""

import pytest

from checks.transfer_paper import metrics


def test_doste_arithmetic() -> None:
    """总答对数相同的三种方法，两侧平均可以不同。"""
    ideal = metrics([2, 0, 0, 8], (2, 8))
    assert ideal["balanced"] == 1
    left = metrics([2, 0, 2, 6], (2, 8))
    right = metrics([0, 2, 0, 8], (2, 8))
    assert left["accuracy"] == right["accuracy"] == 0.8
    assert left["balanced"] == 0.875
    assert right["balanced"] == 0.5


def test_inconsistent_matrix() -> None:
    """转置造成边际改变、缺侧、负数或无效类型都应失败。"""
    for cells in [
        [2, 2, 0, 6],
        [0, 0, 0, 8],
        [3, -1, 4, 4],
        [0.5, 1.5, 0, 8],
        [True, 1, 0, 8],
        [2, 0, 8],
    ]:
        with pytest.raises(ValueError):
            metrics(cells, (2, 8))
    with pytest.raises(ValueError):
        metrics([0, 0, 0, 8], (0, 8))
