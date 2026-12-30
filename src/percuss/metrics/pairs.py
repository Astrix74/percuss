"""比较同折留出的左右或部位，供 checks pairs 和 checks origin 在各自的汇总里计算 AUC 和区间。"""

import numpy as np

from percuss.anatomy.sites import DETAILED, NAMES
from percuss.metrics.bootstrap import RESAMPLES, ratio

SITES = [NAMES[i] for i in DETAILED]


def stratified_counts(
    site: np.ndarray,
    labels: list[int],
    rng: np.random.Generator,
    draws: int = RESAMPLES,
) -> np.ndarray:
    """在各部位内按人有放回重抽。首行是原样本，其余每行记录各人入样次数。"""
    counts = np.zeros((draws + 1, len(site)))
    counts[0] = 1
    for label in labels:
        members = np.flatnonzero(site == label)
        chosen = rng.choice(members, size=(draws, len(members)))
        np.add.at(counts[1:], (np.arange(draws)[:, None], chosen), 1)
    return counts


def within_auc(
    prob: np.ndarray,
    labels: np.ndarray,
    a: int,
    b: int,
    fold: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray:
    """按同一外折内的人对比较左右或两个部位，重复同折重复计数，并列得半分。"""
    first, second = labels == a, labels == b
    score = np.log(prob[:, :, a] / prob[:, :, b])
    x, y = score[:, first, None], score[:, None, second]
    same = fold[:, first, None] == fold[:, None, second]
    # 先按人对汇总历次得分与可比次数，再乘上两人的入样次数。
    points = (same * ((x > y) + 0.5 * (x == y))).sum(axis=0)
    totals = same.sum(axis=0)
    if not totals.any():
        raise ValueError("这两个部位没有同折留出的人对。")
    rows, cols = counts[:, first], counts[:, second]
    return ratio(((rows @ points) * cols).sum(1), ((rows @ totals) * cols).sum(1))


def eligible(people: dict) -> list[str]:
    """保留至少十人的部位，并沿用十一类的固定顺序。"""
    return [name for name in SITES if people[name] >= 10]
