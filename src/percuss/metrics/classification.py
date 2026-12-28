"""把分块概率汇成左右和临床部位概率，按病人统计命中、覆盖和损失。"""

import numpy as np

from percuss.anatomy.sites import DETAILED, PATCH_LEFT, PATCH_SITE
from percuss.metrics.bootstrap import Sample

SITE_MATRIX = np.eye(15)[PATCH_SITE]
COARSE = {
    "wall_septum": ((11, 6), (7, 8, 9, 10)),
    "left_right_cusp": ((7, 9), (8, 10)),
    "above_below": ((6, 7, 8), (9, 10, 11)),
}


def side(site: np.ndarray) -> np.ndarray:
    """左侧包括六个左流出道部位和其余左室。"""
    return (site < 6) | (site == 13)


def left_score(probability: np.ndarray) -> np.ndarray:
    """对同侧分块求和，在取对数前避免浮点舍入造成无穷大。"""
    return np.clip(probability[:, PATCH_LEFT].sum(axis=1), 1e-6, 1 - 1e-6)


def detailed(probability: np.ndarray) -> np.ndarray:
    """只在十一个有细分记录的部位之间重新归一。"""
    values = (probability @ SITE_MATRIX)[:, DETAILED]
    return values / values.sum(axis=1, keepdims=True)


def losses(probability: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """逐人取真实类别概率的负对数，保留同一病人两种预测的对应关系。"""
    return -np.log(probability[np.arange(len(labels)), labels].clip(1e-15, 1.0))


def nll(probability: np.ndarray, labels: np.ndarray) -> float:
    """计算整组病人的平均对数损失。"""
    return float(losses(probability, labels).mean())


def binary_loss(probability: np.ndarray, labels: np.ndarray) -> float:
    """用同一公式计算左右校准与人数对照的对数损失。"""
    return nll(np.column_stack((1 - probability, probability)), labels.astype(int))


def side_and_counts(prior: np.ndarray, left: np.ndarray) -> np.ndarray:
    """保留留一校准的左右概率，在各侧按去掉本人后加一的人数分配概率。"""
    is_left = DETAILED < 6
    result = np.empty_like(prior, dtype=float)
    for mask, total in ((is_left, left), (~is_left, 1 - left)):
        proportions = prior[:, mask]
        result[:, mask] = (
            total[:, None] * proportions / proportions.sum(axis=1, keepdims=True)
        )
    return result


def categorical(
    sample: Sample, prob: np.ndarray, labels: np.ndarray, left: np.ndarray
) -> dict[str, np.ndarray]:
    """左右和部位共用八成最短前缀规则，自信错以各真实侧的全部病例为分母。"""
    order = np.argsort(-prob, axis=1, kind="stable")
    ranked = np.take_along_axis(prob, order, axis=1)
    k = (np.cumsum(ranked, axis=1) < 0.8).sum(1) + 1
    rank = (order == labels[:, None]).argmax(1)
    sure = ranked[:, 0] >= 0.8
    bad = sure & (rank != 0)
    stats = sample.means(
        {
            "top": rank == 0,
            "claim": ranked[:, 0],
            "cover": rank < k,
            "size": k,
            "loss": -np.log(np.clip(prob[np.arange(len(labels)), labels], 1e-15, 1)),
            "confident": sure,
        }
    )
    for key, m in (("wrong_left", left), ("wrong_right", ~left)):
        stats[key] = sample.subset(m).mean(bad[m])
    if prob.shape[1] == 2:
        stats.update(
            sample.subset(sure).means(
                {"confident_top": rank[sure] == 0, "confident_claim": ranked[sure, 0]}
            )
        )
        stats["auc"] = sample.auc(left, prob[:, 1])
    return stats


def side_metrics(
    sample: Sample, prob: np.ndarray, left: np.ndarray
) -> dict[str, np.ndarray]:
    """两类按右、左排列，左侧概率与原五折单模型口径一致。"""
    return categorical(
        sample, np.column_stack((1 - prob, prob)), left.astype(int), left
    )


def standardized(
    sample: Sample, site: np.ndarray, target: np.ndarray, items: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """每次重抽先在各部位内平均，再使用事先固定的试验组部位比例。"""
    total = {k: np.zeros(len(sample.counts)) for k in items}
    for s in np.flatnonzero(target):
        mask = site == s
        part = sample.subset(mask).means({k: v[mask] for k, v in items.items()})
        for k in items:
            total[k] += target[s] * part[k]
    return total


def model_metrics(
    sample: Sample,
    prob: np.ndarray,
    site: np.ndarray,
    left: np.ndarray,
    target: np.ndarray,
) -> dict[str, np.ndarray]:
    """保留原考试部位比例的主结果和按试验组比例计算的痕迹对照。"""
    result = {
        "side_" + k: v for k, v in side_metrics(sample, left_score(prob), left).items()
    }
    keep = np.isin(site, DETAILED)
    d = detailed(prob[keep])
    y = np.searchsorted(DETAILED, site[keep])
    small = sample.subset(keep)
    site_stats = categorical(small, d, y, left[keep])
    result.update({"site_" + k: v for k, v in site_stats.items()})
    all_prob = prob @ SITE_MATRIX
    for name, (a, b) in COARSE.items():
        mask = np.isin(site, a + b)
        score = all_prob[mask][:, a].sum(1) / np.maximum(
            all_prob[mask][:, a + b].sum(1), 1e-15
        )
        result[name] = sample.subset(mask).auc(np.isin(site[mask], a), score)
    if len(site) > sample.counts.shape[1]:
        # 模拟病人每人有多个部位。真人部位构成本身已符合目标，不做重复加权。
        order = np.argsort(-d, axis=1, kind="stable")
        size = (np.cumsum(np.take_along_axis(d, order, 1), axis=1) < 0.8).sum(1) + 1
        rank = (order == y[:, None]).argmax(1)
        matched = standardized(
            small,
            site[keep],
            target,
            {
                "cover": rank < size,
                "top": rank == 0,
                "size": size,
                "loss": -np.log(d[np.arange(len(y)), y].clip(1e-15)),
            },
        )
    else:
        matched = {k: site_stats[k] for k in ("cover", "top", "size", "loss")}
    result.update({"matched_" + k: v for k, v in matched.items()})
    return result


def mass_by_site(sample: Sample, site: np.ndarray, target: np.ndarray) -> np.ndarray:
    """保持目标部位构成不变，同一部位内各心跳按抽中病人的次数分配。"""
    mass = sample.counts[:, sample.person].copy()
    for s in np.unique(site):
        mask = site == s
        mass[:, mask] *= target[s] / mass[:, mask].sum(1, keepdims=True)
    return mass
