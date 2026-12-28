"""仅用试验组汇总量校准左右和部位，逐人留一评估两个对数损失。"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from percuss.anatomy.sites import DETAILED, PATCH_LEFT, PATCH_SITE
from percuss.data.pilot import Pilot

TEMPERATURES = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0)
SITE_MATRIX = np.eye(15)[PATCH_SITE]
RESAMPLES = 2000
RESAMPLE_SEED = 0


def left_score(probability: np.ndarray) -> np.ndarray:
    """对同侧分块求和，在取对数前避免浮点舍入造成无穷大。"""
    return np.clip(probability[:, PATCH_LEFT].sum(axis=1), 1e-6, 1 - 1e-6)


def detailed(probability: np.ndarray) -> np.ndarray:
    """按第 7.3 节只在十一个有细分记录的部位之间重新归一。"""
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


def paired_interval(difference: np.ndarray) -> tuple[float, float]:
    """按病人有放回重抽配对损失差，取均值分布的 2.5% 和 97.5% 分位数。"""
    rng = np.random.default_rng(RESAMPLE_SEED)
    n = len(difference)
    draws = rng.integers(0, n, size=(RESAMPLES, n))
    lower, upper = np.quantile(difference[draws].mean(axis=1), [0.025, 0.975])
    return float(lower), float(upper)


@dataclass(frozen=True)
class Calibration:
    """仅保存左右回归系数、温度与十三个部位的相对权重。"""

    intercept: float
    slope: float
    temperature: float
    weights: np.ndarray

    def apply(self, probability: np.ndarray) -> np.ndarray:
        """先调温和按人数加权，再使每侧分块之和恰好等于校准后的侧别概率。"""
        left = expit(self.intercept + self.slope * logit(left_score(probability)))
        weight = np.r_[self.weights, 1.0, 1.0][PATCH_SITE]
        result = (
            probability.astype(float).clip(1e-30, 1.0) ** (1 / self.temperature)
            * weight
        )
        for mask, total in ((PATCH_LEFT, left), (~PATCH_LEFT, 1 - left)):
            result[:, mask] *= (total / result[:, mask].sum(axis=1))[:, None]
        return result


def fit_logit(score: np.ndarray, left: np.ndarray) -> tuple[float, float]:
    """左右、外壁和不同样本量的校准共用同一个二分类目标。"""
    feature = logit(score.clip(1e-6, 1 - 1e-6))

    def objective(ab: np.ndarray) -> tuple[float, np.ndarray]:
        """按设计试验的弱正则逻辑回归拟合，截距不惩罚，斜率惩罚系数为千分之一。"""
        a, b = ab
        z = a + b * feature
        error = expit(z) - left
        loss = np.sum(np.logaddexp(0, z) - left * z) + 0.0005 * b * b
        return float(loss), np.array([error.sum(), error @ feature + 0.001 * b])

    result = minimize(objective, np.array([0.0, 1.0]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ArithmeticError(f"左右校准未收敛，{result.message}")
    return float(result.x[0]), float(result.x[1])


def fit(probability: np.ndarray, left: np.ndarray, site: np.ndarray) -> Calibration:
    """只在传入的拟合子集上选择温度和回归系数，不查看留出者。"""
    a, b = fit_logit(left_score(probability), left)
    count = np.bincount(site[(site >= 0) & (site < 13)], minlength=13) + 1
    weights = count / count.mean()
    known = np.isin(site, DETAILED)
    labels = np.searchsorted(DETAILED, site[known])

    def loss(temp: float) -> float:
        """按校准后的十一部位损失选择唯一的温度，平手优先低温。"""
        calibrated = Calibration(a, b, temp, weights).apply(probability[known])
        return nll(detailed(calibrated), labels)

    return Calibration(a, b, min(TEMPERATURES, key=loss), weights)


@dataclass(frozen=True)
class PilotScores:
    """保存留一评分及每人对应的预测和损失，供同批病人配对比较。"""

    metrics: dict[str, float]
    confusion: np.ndarray
    raw_left: np.ndarray
    left: np.ndarray
    side_losses: np.ndarray
    site_losses: np.ndarray


def evaluate(probability: np.ndarray, pilot: Pilot) -> PilotScores:
    """逐人留一拟合校准器和人数对照，保留每人的损失用于模型比较。"""
    if len(probability) != len(pilot.ids):
        raise ValueError("试验人数与预测不符")
    calibrated = np.empty_like(probability, dtype=float)
    baseline = np.empty(len(probability))
    prior = np.empty((len(probability), len(DETAILED)))
    for i in range(len(probability)):
        train = np.arange(len(probability)) != i
        left = pilot.left[train]
        sites = pilot.site[train]
        calibration = fit(probability[train], left, sites)
        calibrated[i] = calibration.apply(probability[i : i + 1])[0]
        baseline[i] = left.mean()
        counts = (sites[:, None] == DETAILED).sum(axis=0) + 1
        prior[i] = counts / counts.sum()
    raw = left_score(probability)
    scores = left_score(calibrated)
    known = np.isin(pilot.site, DETAILED)
    labels = np.searchsorted(DETAILED, pilot.site[known])
    prediction = detailed(calibrated[known])
    comparison = side_and_counts(prior[known], scores[known])
    model_losses = losses(prediction, labels)
    comparison_losses = losses(comparison, labels)
    difference = model_losses - comparison_losses
    lower, upper = paired_interval(difference)
    side_losses = -np.log(np.where(pilot.left, scores, 1 - scores))
    confusion = np.zeros((len(DETAILED), len(DETAILED)), dtype=int)
    np.add.at(confusion, (labels, prediction.argmax(axis=1)), 1)
    metrics = {
        "auc": np.asarray(roc_auc_score(pilot.left, scores)).item(),
        "raw_auc": np.asarray(roc_auc_score(pilot.left, raw)).item(),
        "side_loss": float(side_losses.mean()),
        "side_prior": binary_loss(baseline, pilot.left),
        "site_loss": float(model_losses.mean()),
        "site_prior": nll(prior[known], labels),
        "site_side_counts": float(comparison_losses.mean()),
        "site_difference": float(difference.mean()),
        "site_difference_ci95_low": lower,
        "site_difference_ci95_high": upper,
        "bootstrap_samples": RESAMPLES,
        "bootstrap_seed": RESAMPLE_SEED,
        "patients": len(pilot.ids),
        "detailed": int(known.sum()),
    }
    return PilotScores(metrics, confusion, raw, scores, side_losses, model_losses)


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


def compare_sinus(main: PilotScores, control: PilotScores, pilot: Pilot) -> dict:
    """以加正常心跳的主模型减去只看早搏的对照，按病人重抽三项指标的差值。"""
    intervals = {
        "auc": paired_auc_interval(
            pilot.left, main.left, control.left, paired_samples(pilot.left, RESAMPLES)
        ),
        "side_loss": paired_interval(main.side_losses - control.side_losses),
        "site_loss": paired_interval(main.site_losses - control.site_losses),
    }
    return {
        key: {
            "patients": int(
                main.metrics["detailed" if key == "site_loss" else "patients"]
            ),
            "main": main.metrics[key],
            "pvc_only": control.metrics[key],
            "difference": main.metrics[key] - control.metrics[key],
            "ci95": list(interval),
        }
        for key, interval in intervals.items()
    }
