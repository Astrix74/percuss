"""按设计第 6.1 节和 beats2 的固定判据从试验记录分出早搏与正常心跳。"""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.signal import (
    butter,
    filtfilt,
    find_peaks,
    iirnotch,
    resample_poly,
    sosfiltfilt,
)

from percuss.signal.prepare import INDEPENDENT, LEADS, Beat, prepare


@dataclass(frozen=True)
class Cluster:
    """保存一类心跳的中位波形、间期和可信边界，供选择和逐例复核。"""

    count: int
    start: int
    end: int
    valid: bool
    previous: float
    median: np.ndarray

    @property
    def width(self) -> int:
        """给分拍评分提供毫秒宽度，与统一处理后的宽度分开。"""
        return self.end - self.start

    def beat(self, kind: Literal["ectopic", "sinus"]) -> Beat:
        """在检出的 QRS 两端各放宽十毫秒，避免对齐到其他波段。"""
        return prepare(
            self.median, kind, (max(0, self.start - 10), min(self.end + 10, 460))
        )


def read_csv(path: Path) -> np.ndarray:
    """按导联名恢复标准顺序，允许记录列顺序、大小写不同。"""
    with path.open(encoding="utf-8-sig") as f:
        header = [s.strip().lower() for s in next(csv.reader(f))]
        positions = [header.index(name.lower()) for name in LEADS]
        signal = np.genfromtxt(f, delimiter=",", usecols=positions)
    return np.nan_to_num(signal.T)


def band(signal: np.ndarray, low: float, high: float, fs: int = 1000) -> np.ndarray:
    """对所有导联应用二阶零相位带通滤波。"""
    sos = butter(2, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal, axis=1)


def bounds(median: np.ndarray) -> tuple[int, int, bool]:
    """从峰向两边搜索斜率超过峰值 15% 的片段，容许十六毫秒的中断。"""
    padded = np.pad(median[INDEPENDENT], ((0, 0), (200, 200)), mode="edge")
    signal = band(padded, 1, 40)[:, 200:-200]
    energy = np.linalg.norm(np.gradient(signal, axis=1), axis=0)
    smooth = np.convolve(energy, np.ones(8) / 8, mode="same")
    peak = 140 + int(smooth[140:260].argmax())
    active = smooth > 0.15 * smooth[peak]

    def edge(step: int) -> int:
        """从主峰沿一个方向寻找最后一个活跃点。"""
        last = peak
        for distance in range(130):
            index = peak + step * distance
            if active[index]:
                last = index
            elif abs(index - last) > 16:
                break
        return last

    lo, hi = edge(-1), edge(1)
    return lo, hi, max(peak - lo, hi - peak) < 125


def split(signal: np.ndarray, fs: int = 2000) -> list[Cluster]:
    """检测心跳，按八导联形态的相关距离作平均连接聚类。"""
    filtered = band(signal, 0.7, 100, fs)
    y = filtered[:, ::2] if fs == 2000 else resample_poly(filtered, 1000, fs, axis=1)
    for freq in (50, 100, 150):
        b, a = iirnotch(freq, 12, fs=1000)
        y = filtfilt(b, a, y, axis=1)
    slope = np.gradient(band(y, 5, 40), axis=1)
    scale = np.quantile(abs(slope), 0.98, axis=1, keepdims=True) + 1e-9
    energy = np.convolve(np.sum((slope / scale) ** 2, axis=0), np.ones(80) / 80, "same")
    peaks = find_peaks(energy, height=0.15 * np.quantile(energy, 0.98), distance=250)[0]
    intervals = np.diff(peaks)
    prev = (
        np.r_[np.nan, intervals / np.median(intervals)]
        if len(intervals)
        else np.array([np.nan])
    )
    keep = (peaks > 200) & (peaks < y.shape[1] - 260)
    if not keep.any():
        return []
    prev = prev[keep]
    windows = np.stack([y[:, t - 200 : t + 260] for t in peaks[keep]])
    windows -= windows[:, :, 40:80].mean(axis=2, keepdims=True)
    labels = np.ones(len(windows), dtype=int)
    if len(windows) > 1:
        features = windows[:, INDEPENDENT, 100:320].reshape(len(windows), -1)
        distances = np.clip(1 - np.corrcoef(features), 0, 2)
        tree = linkage(distances[np.triu_indices(len(windows), 1)], method="average")
        labels = fcluster(tree, 0.2, criterion="distance")
    groups = []
    for label in np.unique(labels):
        mask = labels == label
        median = np.median(windows[mask], axis=0)
        good = prev[mask & np.isfinite(prev)]
        groups.append(
            Cluster(
                int(mask.sum()),
                *bounds(median),
                float(np.median(good)) if len(good) else 1.0,
                median,
            )
        )
    return groups


def choose(groups: list[Cluster]) -> tuple[Cluster | None, Cluster | None]:
    """综合宽度、提前量和重复次数选早搏，再找最常见的窄心跳。"""
    if not groups:
        return None, None
    repeated = [group.width for group in groups if group.count >= 2 and group.valid]
    base = min(repeated or [group.width for group in groups])

    def score(group: Cluster) -> float:
        """保留 beats2 的单次早搏和边界扣分规则。"""
        return (
            (group.width - base) / 25
            + 4 * (1 - min(group.previous, 1.4))
            + (0 if group.valid else -8)
            + (0.5 if group.count >= 2 else -1.0)
        )

    pvc = max(groups, key=score)
    if not pvc.valid or (pvc.width - base < 15 and pvc.width < 110):
        return None, None
    other = [
        group
        for group in groups
        if group is not pvc and group.valid and group.width < min(pvc.width - 12, 125)
    ]
    return pvc, max(other, key=lambda group: group.count, default=None)
