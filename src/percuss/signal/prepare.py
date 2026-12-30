"""对齐模拟与真人心跳，提取方向、宽度和波形检索所需的特征。"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.signal import butter, sosfiltfilt

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
INDEPENDENT = [0, 1, 6, 7, 8, 9, 10, 11]
LOW = butter(3, 60, fs=1000, btype="lowpass", output="sos")


@dataclass(frozen=True)
class Beat:
    """网络和波形检查都接收八导联、四十点的心跳。"""

    signal: np.ndarray
    kind: Literal["ectopic", "sinus"]


def prepare(
    raw: np.ndarray,
    kind: Literal["ectopic", "sinus"] = "ectopic",
    window: tuple[int, int] | None = None,
) -> Beat:
    """将一千赫兹心跳对齐到八导联共同的斜率能量中心。"""
    filtered, center = aligned(raw, window)
    segment = filtered[:, center - 90 : center + 110].copy()
    segment -= segment[:, :8].mean(axis=1, keepdims=True)
    pooled = segment.reshape(8, 40, 5).mean(axis=2)
    return Beat((pooled / np.sqrt(np.mean(pooled**2))).astype(np.float32), kind)


def aligned(raw: np.ndarray, window: tuple[int, int] | None) -> tuple[np.ndarray, int]:
    """返回两端补过 150 ms 的低通波形和在该波形中的能量中心。"""
    padded = np.pad(raw[INDEPENDENT], ((0, 0), (150, 150)), mode="edge")
    filtered = sosfiltfilt(LOW, padded, axis=1)
    energy = np.sum(np.gradient(filtered, axis=1) ** 2, axis=0)
    if window is not None:
        lo, hi = window
        energy[: 150 + lo] = 0
        energy[150 + hi :] = 0
    if not energy.sum() > 0:
        raise ValueError("没有可对齐的 QRS")
    center = round(float(np.average(np.arange(len(energy)), weights=energy)))
    return filtered, center


def qrs_area(signal: np.ndarray) -> np.ndarray:
    """给逐拍和批量的八导联信号取同一净面积窗，供真人、起搏及正常心跳判方向。"""
    return signal[..., 2:26].sum(axis=-1)


def duration(signal: np.ndarray) -> int:
    """按一毫秒间隔插值后取斜率平方累积量的 2% 至 98% 区间。"""
    points = np.arange(40) * 5
    fine = np.stack([np.interp(np.arange(196), points, row) for row in signal])
    cumulative = np.cumsum(np.sum(np.gradient(fine, axis=1) ** 2, axis=0))
    start, end = np.searchsorted(cumulative, cumulative[-1] * np.array([0.02, 0.98]))
    return int(end - start)


def fraction(beats: np.ndarray) -> np.ndarray:
    """从八个独立导联的第四路提取早搏 V2 的 R 波占比。"""
    v2 = beats[:, 3]
    return v2.max(axis=1) / np.maximum(np.ptp(v2, axis=1), 1e-6)


def unit(signals: np.ndarray) -> np.ndarray:
    """八导联合并中心化，归一后的内积等于 Pearson 相关。"""
    flat = signals.reshape(-1, 320).astype(np.float32)
    flat -= flat.mean(axis=1, keepdims=True)
    return flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)


def paired_inputs(
    ectopic: np.ndarray, sinus: np.ndarray, use_sinus: bool = True
) -> np.ndarray:
    """按人把正常拍配给每一次模拟早搏，维持先人后拍的行序。"""
    normal = np.broadcast_to(sinus[:, None], ectopic.shape)
    return np.concatenate(
        (ectopic, normal if use_sinus else np.zeros_like(normal)), axis=2
    ).reshape(-1, 16, 40)
