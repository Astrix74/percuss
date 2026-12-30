"""将两种长度的心跳按人排列，标签与波形分开传递。"""

from dataclasses import dataclass

import numpy as np

from percuss.anatomy.sites import DETAILED
from percuss.infer.waves import Waves
from percuss.signal.beats import Windows


@dataclass(frozen=True)
class Labels:
    """左右分别记作零和一。部位按十一类的列号编码，未知为负一。"""

    side: np.ndarray
    site: np.ndarray

    def take(self, index: np.ndarray) -> "Labels":
        """只交给训练者指定行的标签。"""
        return Labels(self.side[index], self.site[index])


@dataclass(frozen=True)
class Dataset:
    """按相同行号保存两种输入、学习标签、检验组标记与使用中位早搏的人数。"""

    short: Waves
    long: Waves
    labels: Labels
    test: np.ndarray
    fallback: int

    @classmethod
    def build(
        cls, pairs: list[Windows], left: np.ndarray, site: np.ndarray, test: np.ndarray
    ) -> "Dataset":
        """将公开部位映射到十一列，其他人只用于左右学习。"""
        target = np.where(np.isin(site, DETAILED), np.searchsorted(DETAILED, site), -1)
        return cls(
            Waves.single(np.stack([pair.short for pair in pairs])),
            Waves.multiple(pairs),
            Labels((~left).astype(int), target),
            test,
            sum(pair.fallback for pair in pairs),
        )
