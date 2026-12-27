"""从九个电极的权重和心肌激动时间合成十二导联。"""

import numpy as np


def twelve(potential: np.ndarray) -> np.ndarray:
    """按肢体导联定义和 Wilson 中心端组合九个电极的电位。"""
    ra, la, ll = potential[:3]
    reference = (ra + la + ll) / 3
    return np.stack(
        [
            la - ra,
            ll - ra,
            ll - la,
            ra - (la + ll) / 2,
            la - (ra + ll) / 2,
            ll - (ra + la) / 2,
            *(potential[3:9] - reference),
        ]
    )


def ecg(weights: np.ndarray, activation: np.ndarray, slope: float) -> np.ndarray:
    """按第 5.3 节用毫秒直方图卷积动作电位，前置三十毫秒基线。"""
    if not np.isfinite(activation).all():
        raise ValueError("存在未激动的心肌节点")
    ticks = (activation + 30).astype(np.int32)
    length = max(260, int(ticks.max()) + 35)
    up = 1 / (1 + np.exp(-np.arange(-8, 9) / 1.5))
    plateau = 115 * np.maximum(1 - slope * np.arange(length) / 100, 0)
    kernel = np.convolve(np.diff(up, prepend=0), plateau)[:length]
    potential = np.stack(
        [
            np.convolve(np.bincount(ticks, weight, minlength=length), kernel)[:length]
            for weight in weights
        ]
    )
    return twelve(potential)
