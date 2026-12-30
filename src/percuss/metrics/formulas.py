"""在已对齐的双拍上自动近似论文公式，适用范围见外部评测协议。"""

import numpy as np


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """保留除数为零的位置，配对时再同时排除双方。"""
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def rules(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Yoshida 的 V2S/V3R 与 Betensky 的 V2 移行比。阈值和人群见 comparison-plan。"""
    r = np.maximum(x.max(axis=2).astype(float), 0)
    s = np.maximum(-x.min(axis=2).astype(float), 0)
    index = ratio(s[:, 3], r[:, 4])
    fraction = ratio(r, r + s)
    transition = ratio(fraction[:, 3], fraction[:, 11])
    v3 = (r[:, 2] <= s[:, 2]) & (r[:, 3] <= s[:, 3]) & (r[:, 4] > s[:, 4])
    return index, transition, v3


def zone(waves: np.ndarray) -> np.ndarray:
    """V1 至 V6 从负到正的唯一移行。无信号、多处相等或回退视为无法判断。"""
    r = np.maximum(waves.max(2).astype(float), 0)
    s = np.maximum(-waves.min(2).astype(float), 0)
    below = r < 0.9 * s
    above = r > 1.1 * s
    equal = ~(below | above)
    order = above.astype(int) - below
    valid = ((r + s) > 0).all(1) & (np.diff(order, axis=1) >= 0).all(1)
    exact = equal.sum(1)
    n = below.sum(1)
    valid &= (exact == 1) | ((exact == 0) & (n > 0) & (n < 6))
    return np.where(valid, n + np.where(exact == 1, 1.0, 0.5), np.nan)


def decision(name: str, x: np.ndarray) -> list:
    """只返回论文阈值定义的类别，不把比值解释成概率。"""
    index, transition, _ = rules(x)
    if name == "yoshida":
        values, cut = -index, -1.5
    elif name == "betensky":
        values, cut = transition, 0.60
    elif name == "he":
        tz = zone(x[:, 2:8]) - zone(x[:, 10:16])
        values, cut = -1.15 * tz - 0.494 * index, -0.76
    else:
        raise ValueError("未知公式")
    return [
        ("left" if v >= cut else "right") if np.isfinite(v) else None for v in values
    ]
