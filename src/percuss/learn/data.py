"""将两种长度的心跳按人排列，标签与波形分开传递。"""

from dataclasses import dataclass

import numpy as np

from percuss.anatomy.sites import DETAILED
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
class Waves:
    """每人连续存放若干对心跳，起止下标由累计拍数确定。"""

    x: np.ndarray
    amplitude: np.ndarray
    offsets: np.ndarray

    def relative(self) -> "Waves":
        """保留无量纲的幅度比对数，去掉与记录单位相关的绝对幅度。"""
        return Waves(self.x, self.amplitude[:, 1:], self.offsets)

    def statistics(self, people: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """只用训练者估计幅度尺度。每人总权重相同，恒定列的除数取一。"""
        start = self.offsets[:-1]
        counts = np.diff(self.offsets)[:, None]

        def average(a: np.ndarray) -> np.ndarray:
            """先按人平均各拍，再在训练者之间平均。"""
            return (np.add.reduceat(a, start, axis=0)[people] / counts[people]).mean(0)

        a = self.amplitude.astype(float)
        center = average(a)
        scale = np.sqrt(average((a - center) ** 2))
        return center, np.where(scale > 0, scale, 1)

    def normalize(self, center: np.ndarray, scale: np.ndarray) -> "Waves":
        """复用拟合时保存的幅度均值和标准差。"""
        normalized = (self.amplitude.astype(float) - center) / scale
        return Waves(self.x, normalized.astype(np.float32), self.offsets)

    def standardized(self, people: np.ndarray) -> "Waves":
        """只按指定人群估计参数，再把同一变换应用到全部行。"""
        return (
            self.normalize(*self.statistics(people))
            if self.amplitude.shape[1]
            else self
        )

    @classmethod
    def single(cls, x: np.ndarray) -> "Waves":
        """每人只有一个短窗，幅度不另作输入。"""
        return cls(x, np.empty((len(x), 0), np.float32), np.arange(len(x) + 1))

    @classmethod
    def multiple(cls, pairs: list[Windows]) -> "Waves":
        """两类心跳各除以自己的均方根，另保留早搏幅度及幅度比的对数。"""
        counts = np.array([len(pair.pvc) for pair in pairs])
        pvc = np.concatenate([pair.pvc for pair in pairs])
        normal = np.repeat(np.stack([pair.normal for pair in pairs]), counts, axis=0)
        waves = np.stack((pvc, normal), axis=1)
        rms = np.sqrt(np.mean(waves**2, axis=(2, 3)))
        if not np.all(np.isfinite(rms) & (rms > 0)):
            raise ValueError("逐拍幅度必须是正的有限值。")
        features = np.column_stack((rms[:, 0], rms[:, 0] / rms[:, 1]))
        normalized = waves / rms[:, :, None, None]
        return cls(
            normalized.reshape(len(waves), 16, -1).astype(np.float32),
            np.log(features).astype(np.float32),
            np.r_[0, counts.cumsum()],
        )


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
