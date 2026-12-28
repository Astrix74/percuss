"""在固定的五折和模拟世界里比较定位模型。内置和外接模型都通过同一个接口交付分块概率。"""

from typing import Protocol

import numpy as np


class Locator(Protocol):
    """每折新建一次。输入前八路是早搏，后八路是同一人的正常心跳。"""

    name: str

    def fit(self, x: np.ndarray, patch: np.ndarray, fold: int) -> None:
        """用本折的 [n, 16, 40] 波形与 [n] 分块编号（0 至 47）准备模型。"""
        ...

    def predict(self, x: np.ndarray) -> np.ndarray:
        """只看波形，按原顺序返回 [n, 48] 分块概率。"""
        ...


def validate(probability: np.ndarray, n: int) -> np.ndarray:
    """只检查，不代替模型截断、重排或归一。"""
    p = np.asarray(probability)
    if p.shape != (n, 48):
        raise ValueError(f"概率形状应为 ({n}, 48)，收到 {p.shape}")
    if p.dtype.kind not in "fiu" or not np.isfinite(p).all():
        raise ValueError("概率必须是有限实数")
    if np.any(p < 0):
        raise ValueError("概率不能为负")
    if not np.allclose(p.sum(axis=1, dtype=np.float64), 1, atol=1e-6, rtol=0):
        raise ValueError("每行概率之和必须为 1")
    return p
