"""将已处理的早搏和可选正常心跳变成分块概率与候选波形，供后续报告调用。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from percuss.anatomy.sites import NAMES, PATCH_LEFT
from percuss.metrics.classification import SITE_MATRIX
from percuss.signal.prepare import Beat


@dataclass(frozen=True)
class Match:
    """保留一个候选分块中相关最高的合成心跳。"""

    patch: int
    correlation: float
    wave: np.ndarray


@dataclass(frozen=True)
class Answer:
    """汇总概率地图、左右、八成部位集合和不确定时的原因。"""

    patches: np.ndarray
    left: float
    region: list[str]
    abstain: str | None
    matches: list[Match]


def region(probability: np.ndarray, level: float = 0.8) -> np.ndarray:
    """从大到小取累计概率首次达到指定比例的最短名单，默认八成。"""
    order = np.argsort(-probability, kind="stable")
    return order[: int(np.searchsorted(np.cumsum(probability[order]), level)) + 1]


def representatives(waves: np.ndarray, patch: np.ndarray) -> np.ndarray:
    """从每块模拟心跳固定抽取六十四例，稀有块才允许重复。"""
    bank = []
    for k in range(48):
        candidates = np.flatnonzero(patch == k)
        if not len(candidates):
            raise ValueError(f"分块 {k} 没有代表心跳")
        selected = np.random.default_rng([20261227, k]).choice(
            candidates, 64, replace=len(candidates) < 64
        )
        bank.append(waves[selected])
    return np.stack(bank)


def similarity(waves: np.ndarray, examples: np.ndarray) -> np.ndarray:
    """计算八导联拼接后的 Pearson 相关，一次比较全部候选。"""

    def centered(values: np.ndarray) -> np.ndarray:
        """逐拍去均值并归一化，使内积等于相关。"""
        rows = values.reshape(-1, 320).astype(float)
        rows -= rows.mean(axis=1, keepdims=True)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True).clip(1e-12)

    return (centered(waves) @ centered(examples).T).reshape(-1, 48, 64)


def locate(directory: Path, pvc: Beat, sinus: Beat | None = None) -> Answer:
    """对单人取五个模型的平均，校准后查找候选，未检出早搏由上游分拍处理。"""
    from safetensors.torch import load_file

    from percuss.infer.calibrate import Calibration
    from percuss.infer.network import network, probabilities

    if pvc.kind != "ectopic" or (sinus is not None and sinus.kind != "sinus"):
        raise ValueError("心跳类型与输入位置不符")
    with np.load(directory / "calibration.npz", allow_pickle=False) as values:
        calibration = Calibration(
            float(values["intercept"]),
            float(values["slope"]),
            float(values["temperature"]),
            values["weights"],
        )
        threshold = float(values["threshold"])
        examples = values["examples"]
        use_sinus = bool(values["use_sinus"])
    other = (
        sinus.signal if sinus is not None and use_sinus else np.zeros_like(pvc.signal)
    )
    inputs = np.concatenate((pvc.signal, other))[None]
    outputs = []
    model = network()
    for seed in range(5):
        model.load_state_dict(load_file(str(directory / f"model-{seed}.safetensors")))
        outputs.append(probabilities(model.eval(), inputs))
    p = calibration.apply(np.mean(outputs, axis=0))[0]
    left = float(p[PATCH_LEFT].sum())
    sites = [NAMES[i] for i in region(p @ SITE_MATRIX)]
    correlations = similarity(pvc.signal, examples)[0]
    matches = []
    for k in np.argsort(-p)[:5]:
        j = correlations[k].argmax()
        matches.append(Match(int(k), float(correlations[k, j]), examples[k, j]))
    reason = None
    if 1 - correlations.max() > threshold:
        reason = "与最接近的模拟心跳差别过大"
    elif max(left, 1 - left) < 0.8:
        reason = "左右两侧的概率都低于八成"
    return Answer(p, left, sites, reason, matches)
