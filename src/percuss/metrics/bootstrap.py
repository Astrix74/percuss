"""按病人配对重抽，为同一批预测计算区间和加权统计量。"""

from dataclasses import dataclass

import numpy as np

RESAMPLES = 2000
RESAMPLE_SEED = 0
# weights 的第零行是原样本，后面每行代表一次按人重抽。
DRAWS = 2000


def weights(n: int, draws: int = DRAWS) -> np.ndarray:
    """生成每个人在原样本和各轮重抽中出现的次数，多组预测共用同一组抽样计数。"""
    ids = np.random.default_rng(0).integers(0, n, (draws, n))
    counts = np.ones((draws + 1, n))
    counts[1:] = np.bincount(
        (ids + np.arange(draws)[:, None] * n).ravel(), minlength=draws * n
    ).reshape(draws, n)
    return counts


def interval(values: np.ndarray) -> dict:
    """保留点估计和成对重抽的百分位区间，另报有效重抽次数。"""
    valid = values[1:][np.isfinite(values[1:])]
    if not np.isfinite(values[0]) or not len(valid):
        raise ValueError("指标没有可用的点估计或区间")
    return {
        "estimate": float(values[0]),
        "ci95": np.quantile(valid, [0.025, 0.975]).tolist(),
        "valid": len(valid),
    }


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """重抽中没有对应病人时将该指标记为缺失，不把分母为零当成答错。"""
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


@dataclass(frozen=True)
class Sample:
    """把逐拍统计量先合到病人，再用同一组计数进行全部重抽。"""

    counts: np.ndarray
    person: np.ndarray

    def subset(self, mask: np.ndarray) -> "Sample":
        """筛选心跳时保留原有病人编号和重抽权重。"""
        return Sample(self.counts, self.person[mask])

    def means(self, items: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """把多项指标一起累加，保留每位病人的有效心跳数。"""
        columns = np.column_stack([np.ones(len(self.person)), *items.values()])
        by_person = np.zeros((self.counts.shape[1], columns.shape[1]))
        np.add.at(by_person, self.person, columns)
        total = self.counts @ by_person
        return dict(zip(items, ratio(total[:, 1:], total[:, :1]).T, strict=True))

    def mean(self, v: np.ndarray) -> np.ndarray:
        """按当次抽到的总心跳数求均值。"""
        return self.means({"value": v})["value"]

    def auc(self, y: np.ndarray, score: np.ndarray) -> np.ndarray:
        """先数每对病人的正负胜场，再按两人重复次数之积求 AUC，并列计半分。"""
        pos = self.person[y]
        neg = self.person[~y]
        n = self.counts.shape[1]
        a, b = score[y], score[~y]
        order = np.argsort(b)
        # 前缀计数让每个阳性分数只需查两次表，不构造逐拍两两比较的矩阵。
        prefix = np.zeros((len(b) + 1, n), np.int32)
        prefix[np.arange(1, len(b) + 1), neg[order]] = 1
        np.cumsum(prefix, axis=0, out=prefix)
        lo = np.searchsorted(b[order], a, side="left")
        hi = np.searchsorted(b[order], a, side="right")
        pair = np.zeros((n, n))
        np.add.at(pair, pos, prefix[lo] + prefix[hi])
        wins = np.sum((self.counts @ pair) * self.counts, axis=1) * 0.5
        totals = (self.counts @ np.bincount(pos, minlength=n)) * (
            self.counts @ np.bincount(neg, minlength=n)
        )
        return ratio(wins, totals)


def medians(values: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """逐列求带权中位数，恰好平分时取相邻两个有权样本的均值。"""
    a = values.reshape(len(values), -1)
    order = np.argsort(a, axis=0, kind="stable")
    out = np.empty((len(mass), a.shape[1]))
    boundary = mass.sum(axis=1) * 0.5
    # 先按原样本分布确定一个较窄的查找区间。重抽中落在区间外的列再完整搜索。
    for start in range(0, a.shape[1], 32):
        ranks = order[:, start : start + 32]
        cumulative = mass[0][ranks].cumsum(axis=0)
        before = np.zeros_like(ranks, dtype=float)
        bounds = []
        for j, idx in enumerate(ranks.T):
            low, high = np.searchsorted(
                cumulative[:, j], boundary[0] * np.array([0.87, 1.13])
            )
            before[idx[:low], j] = 1
            bounds.append((low, min(high + 1, len(idx))))
        initial = mass @ before
        for j, (low, high) in enumerate(bounds):
            idx = ranks[:, j]
            ordered = a[idx, start + j]
            cdf = mass[:, idx[low:high]].cumsum(axis=1) + initial[:, j, None]
            # 浮点加法的次序可能不同，使用相对于总权重的舍入容差识别平分。
            tol = boundary[:, None] * 1e-12
            first = (cdf < boundary[:, None] - tol).sum(axis=1) + low
            last = (cdf <= boundary[:, None] + tol).sum(axis=1) + low
            rare = np.flatnonzero((first == low) | (last >= high))
            if len(rare):
                full = mass[np.ix_(rare, idx)].cumsum(axis=1)
                first[rare] = (full < boundary[rare, None] - tol[rare]).sum(axis=1)
                last[rare] = (full <= boundary[rare, None] + tol[rare]).sum(axis=1)
            out[:, start + j] = (ordered[first].astype(float) + ordered[last]) / 2
    return out.reshape((len(mass), *values.shape[1:]))


def paired_interval(difference: np.ndarray) -> tuple[float, float]:
    """按病人有放回重抽配对损失差，取均值分布的 2.5% 和 97.5% 分位数。"""
    rng = np.random.default_rng(RESAMPLE_SEED)
    n = len(difference)
    draws = rng.integers(0, n, size=(RESAMPLES, n))
    lower, upper = np.quantile(difference[draws].mean(axis=1), [0.025, 0.975])
    return float(lower), float(upper)


def paired_samples(labels: np.ndarray, count: int) -> np.ndarray:
    """按病人重抽两组预测共用的行号，只抽到一侧时重新抽取以便计算 AUC。"""
    if len(np.unique(labels)) != 2:
        raise ValueError("比较 AUC 需要同时有左右两侧病人")
    rng = np.random.default_rng(RESAMPLE_SEED)
    samples = []
    while len(samples) < count:
        index = rng.integers(0, len(labels), len(labels))
        y = labels[index]
        if y.any() and not y.all():
            samples.append(index)
    return np.stack(samples)


def paired_auc_interval(
    labels: np.ndarray, main: np.ndarray, control: np.ndarray, samples: np.ndarray
) -> tuple[float, float]:
    """每次重抽都比较所有左右病人对的排序，平分并列者，得到两组 AUC 的差。"""

    def concordance(values: np.ndarray) -> np.ndarray:
        """左侧病人的预测分高于右侧时记一分，并列时记半分。"""
        diff = values[labels, None] - values[~labels]
        return (diff > 0) + 0.5 * (diff == 0)

    delta = concordance(main) - concordance(control)
    counts = np.stack([np.bincount(i, minlength=len(labels)) for i in samples])
    left, right = counts[:, labels], counts[:, ~labels]
    # 重抽多次的病人在所有左右配对中按出现次数加权。
    totals = ((left @ delta) * right).sum(axis=1)
    differences = totals / (left.sum(axis=1) * right.sum(axis=1))
    low, high = np.quantile(differences, [0.025, 0.975])
    return float(low), float(high)


def cell(item: dict) -> str:
    """给表内每个估计同时标上按人重抽的 95% 区间。"""
    lo, hi = item["ci95"]
    return f"{item['estimate']:.4f} [{lo:.4f}, {hi:.4f}]"
