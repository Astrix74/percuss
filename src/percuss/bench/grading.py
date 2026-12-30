"""外部答卷的统一计分。全零行仅在内部代表参测者主动弃答。"""

import numpy as np
from scipy.stats import rankdata

from percuss.bench.tasks import CLASSES
from percuss.metrics.bootstrap import Sample, interval, weights
from percuss.metrics.classification import losses


def mean(values: np.ndarray) -> float | None:
    """没有有效观测时保留空值，JSON 不写 NaN。"""
    return float(values.mean()) if len(values) else None


def grade(
    task: str,
    y: np.ndarray,
    p: np.ndarray,
    *,
    probability: bool,
    centers: np.ndarray | None = None,
    positions: np.ndarray | None = None,
) -> dict:
    """已验证的同序预测只在已回答者内计概率和距离，全体用于命中率。"""
    classes = CLASSES[task]
    answered = p.any(axis=1)
    first = p.argmax(1)
    ok = answered & (first == y)
    by_class = {}
    for i, label in enumerate(classes):
        mask = y == i
        by_class[label] = {
            "total": int(mask.sum()),
            "correct": int(ok[mask].sum()),
            "wrong": int((answered[mask] & ~ok[mask]).sum()),
            "abstained": int((~answered[mask]).sum()),
            "recall": mean(ok[mask]),
        }
    result = {
        "total": len(y),
        "answered": int(answered.sum()),
        "abstained": int((~answered).sum()),
        "answer_rate": mean(answered),
        "correct": int(ok.sum()),
        "accuracy": mean(ok),
        "accuracy_answered": mean(ok[answered]),
        "per_class": by_class,
    }
    a, b = p[answered], y[answered]
    if task == "side":
        result["balanced_accuracy"] = (
            float(np.mean([ok[y == i].mean() for i in (0, 1)]))
            if len(np.unique(y)) == 2
            else None
        )
    if task == "patch48":
        if centers is None or positions is None:
            raise ValueError("分块任务缺少本折中心或真实位置")
        d = np.linalg.norm(centers[first[answered]] - positions[answered], axis=1)
        result.update(
            median_mm=float(np.median(d)) if len(d) else None, mean_mm=mean(d)
        )
    if task == "site15":
        outside = np.array([k not in CLASSES["site11"] for k in classes])
        result["outside_top1"] = int(outside[first[answered]].sum())
        if probability:
            result["outside_mass"] = mean(a[:, outside].sum(1))
    if not probability:
        return result
    result["log_loss"] = mean(losses(a, b))
    if task == "side":
        # 左侧在第 0 列，按平均秩处理并列，缺任一侧时不计算。
        n = int((b == 0).sum())
        result["auc"] = (
            float(
                (rankdata(a[:, 0])[b == 0].sum() - n * (n + 1) / 2) / (n * (len(b) - n))
            )
            if 0 < n < len(b)
            else None
        )
        return result
    order = np.argsort(-a, axis=1, kind="stable")
    rank = (order == b[:, None]).argmax(1)
    cumulative = np.cumsum(np.take_along_axis(a, order, axis=1), axis=1)
    # 例如十进制的 0.7 + 0.1。只吸收逐项浮点求和的舍入误差。
    eps = np.arange(1, a.shape[1] + 1) * np.finfo(float).eps
    end = (cumulative < 0.8 - eps).sum(1)
    covered = rank <= end
    result.update(
        top3=float((rank < 3).sum() / len(y)),
        coverage80=float(covered.sum() / len(y)),
        coverage80_answered=mean(covered),
        size80=mean(end + 1),
        claimed80=mean(cumulative[np.arange(len(b)), end]),
    )
    return result


def paired(
    task: str, y: np.ndarray, a: np.ndarray, b: np.ndarray, people: np.ndarray
) -> dict:
    """A 减 B。先形成逐题差值，再按人配对重抽，相同人各拍共同进入。"""
    groups, index = np.unique(people, return_inverse=True)
    sample = Sample(weights(len(groups)), index)
    hit_a = a.any(1) & (a.argmax(1) == y)
    hit_b = b.any(1) & (b.argmax(1) == y)
    diff = hit_a.astype(float) - hit_b
    metric = "balanced_accuracy" if task == "side" else "accuracy"
    if task == "side":
        if len(np.unique(y)) < 2:
            return {"metric": metric, "estimate": None, "ci95": None, "valid": 0}
        changes = np.mean(
            [sample.subset(y == i).mean(diff[y == i]) for i in (0, 1)], axis=0
        )
    else:
        changes = sample.mean(diff)
    return {"metric": metric, **interval(changes)}
