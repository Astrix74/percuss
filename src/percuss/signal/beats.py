"""从真人心电记录中分出早搏与正常心跳，供试验组和终考使用。"""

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

from percuss.signal.prepare import INDEPENDENT, LEADS, LOW, Beat, aligned, prepare

BEFORE_MS = 200
AFTER_MS = 260
WINDOW_MS = BEFORE_MS + AFTER_MS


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
        return prepare(self.median, kind, self.window)

    @property
    def window(self) -> tuple[int, int]:
        """短窗和逐拍长窗用同一范围搜索能量中心。"""
        return max(0, self.start - 10), min(self.end + 10, WINDOW_MS)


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
    return _groups(signal, fs)[0]


def _groups(
    signal: np.ndarray, fs: int
) -> tuple[list[Cluster], np.ndarray, list[np.ndarray]]:
    """同时保留滤波后的连续记录与每组的峰位置，旧接口只取分组。"""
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
    keep = (peaks > BEFORE_MS) & (peaks < y.shape[1] - AFTER_MS)
    if not keep.any():
        return [], y, []
    prev = prev[keep]
    windows = np.stack([y[:, t - BEFORE_MS : t + AFTER_MS] for t in peaks[keep]])
    windows -= windows[:, :, 40:80].mean(axis=2, keepdims=True)
    labels = np.ones(len(windows), dtype=int)
    if len(windows) > 1:
        features = windows[:, INDEPENDENT, 100:320].reshape(len(windows), -1)
        distances = np.clip(1 - np.corrcoef(features), 0, 2)
        tree = linkage(distances[np.triu_indices(len(windows), 1)], method="average")
        labels = fcluster(tree, 0.2, criterion="distance")
    groups = []
    positions = []
    for label in np.unique(labels):
        mask = labels == label
        positions.append(peaks[keep][mask])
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
    return groups, y, positions


@dataclass(frozen=True)
class Windows:
    """保存原来的双拍输入、未归一的逐次早搏与正常中位波形，标记早搏回退。"""

    short: np.ndarray
    pvc: np.ndarray
    normal: np.ndarray
    fallback: bool


def _centers(y: np.ndarray, peaks: np.ndarray, group: Cluster) -> np.ndarray:
    """以毫秒为单位给出同组各次心跳在连续记录中的能量中心。"""
    centers = []
    for peak in peaks:
        start = peak - BEFORE_MS
        _, center = aligned(y[:, start : start + WINDOW_MS], group.window)
        centers.append(start + center - 150)
    return np.array(centers)


def selected_ectopics(
    signal: np.ndarray, fs: int = 2000
) -> tuple[np.ndarray, np.ndarray] | None:
    """仅对双拍齐全者返回十二导联中位早搏和每次早搏的能量中心。"""
    groups, y, positions = _groups(signal, fs)
    pvc, normal = choose(groups)
    if pvc is None or normal is None:
        return None
    peaks = next(p for group, p in zip(groups, positions, strict=True) if group is pvc)
    return pvc.median, _centers(y, peaks, pvc)


def _segments(
    y: np.ndarray,
    filtered: np.ndarray,
    peaks: np.ndarray,
    group: Cluster,
    compact: bool,
) -> tuple[np.ndarray, bool]:
    """逐拍对齐后按长窗或现有短窗取样。全组不够长时用中位波形，缺失的尾部延用端点。"""
    before, after, step = (90, 110, 5) if compact else (100, 400, 4)
    beats = []
    for zero in _centers(y, peaks, group):
        if zero >= before and zero + after <= y.shape[1]:
            beats.append(filtered[:, zero - before : zero + after])
    fallback = not beats
    if fallback:
        wave, center = aligned(group.median, group.window)
        beats.append(
            np.pad(wave, ((0, 0), (0, 400)), mode="edge")[
                :, center - before : center + after
            ]
        )
    segments = np.stack(beats)
    segments -= segments[:, :, :8].mean(2, keepdims=True)
    return segments.reshape(len(beats), 8, -1, step).mean(3), fallback


def paired_windows(
    signal: np.ndarray, fs: int = 2000, *, compact: bool = False
) -> Windows | None:
    """从同一次分组中提取两种输入，缺任意一类心跳时不纳入学习。"""
    result = segment(signal, fs)
    pvc, normal = choose(result.groups)
    if pvc is None or normal is None:
        return None
    return result.windows(pvc, normal, compact=compact)


@dataclass(frozen=True)
class Segmentation:
    """一次分拍得到的各组、连续波形和逐组峰位置。"""

    groups: list[Cluster]
    signal: np.ndarray
    positions: list[np.ndarray]

    def windows(
        self, pvc: Cluster, normal: Cluster, *, compact: bool = False
    ) -> Windows:
        """按自动或人工指定的组提取短窗中位拍和逐次早搏。"""
        groups, y, positions = self.groups, self.signal, self.positions
        filtered = sosfiltfilt(LOW, y[INDEPENDENT], axis=1)
        peaks = {
            id(group): times for group, times in zip(groups, positions, strict=True)
        }
        beats, fallback = _segments(y, filtered, peaks[id(pvc)], pvc, compact)
        sinus, _ = _segments(y, filtered, peaks[id(normal)], normal, compact)
        short = np.concatenate(
            (pvc.beat("ectopic").signal, normal.beat("sinus").signal)
        )
        return Windows(short, beats, np.median(sinus, axis=0), fallback)


def segment(signal: np.ndarray, fs: int = 2000) -> Segmentation:
    """保留提取两种输入所需的完整分拍结果。"""
    return Segmentation(*_groups(signal, fs))


def baseline(groups: list[Cluster]) -> int:
    """在非空分组中确定自动选拍和人工改选共用的宽度基准。"""
    repeated = [group.width for group in groups if group.count >= 2 and group.valid]
    return min(repeated or [group.width for group in groups])


def rejection(pvc: Cluster, base: int) -> str | None:
    """说明所选组的边界或宽度为什么不符合早搏要求。"""
    if not pvc.valid:
        return "所选组的心跳边界不可信。"
    if pvc.width - base < 15 and pvc.width < 110:
        return "所选组的宽度不足 110 ms，且比基准宽不到 15 ms。"
    return None


def normal(groups: list[Cluster], pvc: Cluster) -> Cluster | None:
    """按已选早搏的宽度筛选正常心跳，取出现最多的一组。"""
    other = [
        group
        for group in groups
        if group is not pvc and group.valid and group.width < min(pvc.width - 12, 125)
    ]
    return max(other, key=lambda group: group.count, default=None)


def choose(groups: list[Cluster]) -> tuple[Cluster | None, Cluster | None]:
    """综合宽度、提前量和重复次数选早搏，再找最常见的窄心跳。"""
    if not groups:
        return None, None
    base = baseline(groups)

    def score(group: Cluster) -> float:
        """保留 beats2 的单次早搏和边界扣分规则。"""
        return (
            (group.width - base) / 25
            + 4 * (1 - min(group.previous, 1.4))
            + (0 if group.valid else -8)
            + (0.5 if group.count >= 2 else -1.0)
        )

    pvc = max(groups, key=score)
    if rejection(pvc, base):
        return None, None
    return pvc, normal(groups, pvc)
