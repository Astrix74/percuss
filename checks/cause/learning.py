"""分清两道题：相同人数下哪组更好学，增加训练人数是否仍有收益。checks cause --part learning 把两种分类器的成绩分别写进 docs/research/cause.json。"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from checks.cause.stats import Sample
from checks.clinical.gap import NOISE, job, virtual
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
    """配平对照沿用十折内选惩罚的做法。人数曲线用另一种模型，十二次划分分别与打乱标签比较。"""
    labels = np.searchsorted(real.sites, real.labels)
    matched = {}
    curves = {}
    for kind, repeats in (("real", 6), ("shuffled", 12), ("simulation", 8)):
        fixed = []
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
            if seed < repeats:
                fixed.append(job((waves, target, seed)))
            for size, values in scores.items():
                values.append(curve(waves, target, size, seed))
        matched[kind] = summarize(fixed)
        curves[kind] = {str(size): summarize(values) for size, values in scores.items()}
    return {"n": len(real.labels), "matched": matched, "curve": curves}
