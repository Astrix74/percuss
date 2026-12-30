"""从选中的早搏构造两种十秒输入，为固定网络和五个随机网络缓存无标签特征。

由 uv run python -m checks origin 和 origin-final 调用，特征存入 runs/origin/features/。
"""

import hashlib
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from checks.origin.founder import Founder, preprocess, pretrained, weights
from checks.origin.models import Average, Regression
from percuss.learn.data import Dataset, Labels
from percuss.learn.features import packaged
from percuss.learn.network import Setting
from percuss.learn.validation import Fit, Fold, Method, Neural
from percuss.metrics.classification import nll
from percuss.run import save
from percuss.signal.beats import selected_ectopics
from percuss.study.records import read_archive, signal_array


def raw_segments(signal: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """以毫秒计时的早搏为中心截取十秒原件，越界时循环取值，每人最多均匀取五拍。"""
    chosen = np.rint(np.linspace(0, len(centers) - 1, min(5, len(centers)))).astype(int)
    result = []
    for zero in centers[chosen]:
        times = (2 * zero + np.arange(-10000, 10000)) % signal.shape[1]
        result.append(resample_poly(signal[:, times], 1, 4, axis=1))
    return np.stack(result)


def repeated(median: np.ndarray) -> np.ndarray:
    """将 1 kHz 的十二导联中位早搏每秒放一次，两拍之间用直线补齐。"""
    gap = 1000 - median.shape[1]
    bridge = np.linspace(median[:, -1], median[:, 0], gap + 2, axis=1)[:, 1:-1]
    period = np.concatenate((median, bridge), axis=1)
    return resample_poly(np.tile(period, (1, 10)), 1, 2, axis=1, padtype="wrap")


def inputs(signal: np.ndarray) -> np.ndarray | None:
    """首段是重复中位早搏，后续每段对应一次实际早搏。"""
    selected = selected_ectopics(signal)
    if selected is None:
        return None
    median, centers = selected
    return np.stack(
        [preprocess(s) for s in (repeated(median), *raw_segments(signal, centers))]
    )


@torch.inference_mode()
def extract(model: torch.nn.Module, x: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """每段算一次特征，按人分别保留重复中位拍和多次原始片段的均值。"""
    model.eval()
    outputs = (
        torch.cat([model(batch) for batch in torch.from_numpy(x).split(8)])
        .numpy()
        .astype(float)
    )
    if not np.all(np.isfinite(outputs)):
        raise ArithmeticError("特征出现非有限值。")
    return np.stack(
        [
            np.stack((outputs[a], outputs[a + 1 : b].mean(0)))
            for a, b in pairwise(offsets)
        ],
        axis=0,
    )


def prepare_features(archive: Path, root: Path, data: Dataset) -> Path:
    """在交叉验证前按来源、模型和代码缓存，只传入波形，不读取诊断标签。"""
    path_weights = weights()
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        Path("checks/origin/founder.py"),
        Path("src/percuss/signal/beats.py"),
        Path("uv.lock"),
    ):
        digest.update(path.read_bytes())
    digest.update(data.short.x.tobytes())
    folder = root / "features" / digest.hexdigest()[:16]
    names = ["trained", *(f"random-{i}" for i in range(5))]
    if all((folder / f"{name}.npz").exists() for name in names):
        return folder
    _, pairs = read_archive(
        archive, lambda stream: inputs(signal_array(stream)), include_pilot=True
    )
    segments = [p for p in pairs if p is not None]
    if len(segments) != len(data.short.x):
        raise ValueError("特征输入人数与双拍表不一致。")
    offsets = np.r_[0, np.cumsum([len(p) for p in segments])]
    x = np.concatenate(segments)
    for i, name in enumerate(names):
        path = folder / f"{name}.npz"
        if path.exists():
            continue
        torch.manual_seed(20261230 + i)
        model = pretrained(path_weights) if i == 0 else Founder()
        features = extract(model, x, offsets)
        if features.shape != (len(segments), 2, 1024):
            raise ValueError("特征应按人、输入形式、通道排列。")
        save(path, features=features)
        del model
        print(f"已完成第 {i + 1} 组十二导联特征。", flush=True)
    return folder


@dataclass(frozen=True)
class FeatureChoice:
    """两个输入形式在相同内折上竞争，随机网络先平均概率再选形式。"""

    features: list[np.ndarray]

    def fit(self, fold: Fold, y: Labels) -> Fit:
        """只看内折已知部位者的联合损失，平手优先原始片段。"""
        truth = y.site[fold.validation]
        known = truth >= 0
        results = []
        for col in (1, 0):
            model = Average([Regression(x[:, col]) for x in self.features])
            result = model.fit(fold, y)
            results.append(Fit(result.validation, result.prob, (col,)))
        return min(results, key=lambda r: nll(r.validation[known], truth[known]))


def additional(data: Dataset, folder: Path) -> dict[str, Method]:
    """载入随包五组起始参数和已缓存的六组特征。"""

    def read(name: str) -> np.ndarray:
        """每个文件只包含两种形式的特征矩阵。"""
        with np.load(folder / f"{name}.npz", allow_pickle=False) as z:
            values = z["features"]
            if (
                values.shape != (len(data.short.x), 2, 1024)
                or not np.isfinite(values).all()
            ):
                raise ValueError("十二导联特征缓存不完整。")
            return values

    settings = tuple(
        Setting(2, e, rate) for rate in (0.002, 0.0002) for e in (10, 30, 90)
    )
    return {
        "candidate3": Neural(
            data.short, settings, 5, tuple(m.state_dict() for m in packaged())
        ),
        "candidate4": FeatureChoice([read("trained")]),
        "founder_random": FeatureChoice([read(f"random-{i}") for i in range(5)]),
    }
