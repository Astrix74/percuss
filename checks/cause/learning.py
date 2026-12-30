"""增加训练人数，真人、打乱标签的真人和虚拟病人的收益各怎样变化？checks cause --part learning 写进 docs/research/cause.json。"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from checks.cause.stats import Sample
from checks.clinical.gap import NOISE, virtual
from percuss.simulate.library import Library


def curve(
    waves: np.ndarray, labels: np.ndarray, size: int, seed: int
) -> tuple[float, float, float]:
    """先分五折再缩小训练组，只在训练组拟合标准化、二十个主成分与固定惩罚的回归。"""
    rng = np.random.default_rng(seed)
    features = waves.reshape(len(waves), -1)
    classes = len(np.unique(labels))
    total = np.zeros(3)
    for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(
        features, labels
    ):
        if size < len(train):
            train = rng.permutation(train)[:size]
        counts = np.bincount(labels[train], minlength=classes) + 1
        prior = counts / counts.sum()
        model = make_pipeline(
            StandardScaler(),
            PCA(min(20, len(train) - 1), random_state=seed),
            LogisticRegression(alpha=100.0, max_iter=500),
        )
        model.fit(features[train], labels[train])
        # 小训练组可能碰不到某个部位，所有部位仍保留千分之一的概率下限。
        probability = np.full((len(test), classes), 1e-3)
        probability[:, model.classes_] = np.maximum(
            model.predict_proba(features[test]), 1e-3
        )
        probability /= probability.sum(1, keepdims=True)
        truth = labels[test]
        gain = np.log(probability[np.arange(len(test)), truth]) - np.log(prior[truth])
        total += [
            gain.sum(),
            (probability.argmax(1) == truth).sum(),
            (prior.argmax() == truth).sum(),
        ]
    gain, top, common = total / len(labels)
    return float(gain), float(top), float(common)


def summarize(rows: list[tuple[float, float, float]]) -> dict:
    """正数表示波形比仅按训练人数猜的对数损失低。"""
    gain, first, prior = np.mean(rows, axis=0)
    return {
        "repeats": len(rows),
        "gain": float(gain),
        "top": float(first),
        "most_common": float(prior),
    }


def analyze(library: Library, real: Sample) -> dict:
    """三组用相同的人数、部位比例和十二次划分。人数固定时的比较见 checks/clinical/gap.py。"""
    labels = np.searchsorted(real.sites, real.labels)
    curves = {}
    for kind in ("real", "shuffled", "simulation"):
        scores = {size: [] for size in (40, 80, 120, 161)}
        for seed in range(12):
            target = (
                np.random.default_rng(seed).permutation(labels)
                if kind == "shuffled"
                else labels
            )
            waves = (
                virtual(library, real.labels, seed, NOISE)
                if kind == "simulation"
                else real.x
            )
            for size, values in scores.items():
                values.append(curve(waves, target, size, seed))
        curves[kind] = {str(size): summarize(values) for size, values in scores.items()}
    return {"n": len(real.labels), "curve": curves}
