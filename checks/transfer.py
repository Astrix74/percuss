"""用同一份十一类概率拆开左右与同侧损失，按固定构成比较两域。"""

from collections.abc import Iterable

import numpy as np
from scipy.stats import t

from percuss.bench.grading import grade
from percuss.bench.tasks import CLASSES

LABELS = CLASSES["site11"]
LEFT = np.arange(11) < 5
COMPONENTS = ("T", "S", "W")
COLUMNS = tuple(
    f"{prefix}_{component}"
    for prefix in ("clinical", "sim", "gap")
    for component in COMPONENTS
) + ("raw_gap", "composition", "dominance")
EPS = 1e-15


def normalize(p: np.ndarray) -> np.ndarray:
    """与 v2 的容差一致，只接受全答的完整概率。"""
    p = np.asarray(p)
    if (
        p.ndim != 2
        or p.shape[1] != 11
        or not len(p)
        or p.dtype.kind not in "fiu"
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("每行需要 11 个有限概率")
    p = p.astype(float)
    mass = p.sum(axis=1, keepdims=True)
    if np.any(np.abs(mass - 1) > 1e-6):
        raise ValueError("存在弃答或概率和无效")
    return p / mass


def losses(y: np.ndarray, p: np.ndarray, *, kind: str = "probability") -> np.ndarray:
    """先统一平滑再用概率乘法公式分解，保留原分布用于正式评分。"""
    if (
        kind != "probability"
        or y.shape != (len(p),)
        or y.dtype.kind not in "iu"
        or np.any((y < 0) | (y >= 11))
    ):
        raise ValueError("硬标签或真值无效，不能分解")
    q = np.maximum(normalize(p), EPS)
    q /= q.sum(1, keepdims=True)
    a = q[np.arange(len(y)), y]
    b = np.sum(q * (LEFT[y, None] == LEFT), axis=1)
    z = -np.log(np.column_stack([a, b, a / b]))
    if np.max(abs(z[:, 0] - z[:, 1:].sum(1))) > 1e-11:
        raise ArithmeticError("损失链式恒等式不成立")
    return z


def score_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """保留 Bench v2 计分，另报诊断平滑差、校准和并列规则下的同侧结果。"""
    z = losses(y, p)
    p = normalize(p)
    metrics = grade("site11", y, p, probability=True)
    same = LEFT[y, None] == LEFT
    mass = np.sum(p * same, axis=1)
    first = p.argmax(1)
    known = (np.where(same, p, -1).argmax(1) == y) & (mass > 0)
    delta = float(z[:, 0].mean() - metrics["log_loss"])
    if abs(delta) > 1e-11:
        raise ArithmeticError("诊断与 v2 的总损失差超过数值上限")
    recall = [m["recall"] for m in metrics["per_class"].values() if m["total"]]
    confidence = p.max(1)
    bins = np.minimum(9, (10 * confidence).astype(int))
    residual = confidence - (first == y)
    return {
        "v2": metrics,
        "macro_recall": float(np.mean(recall)),
        "zero_hits": int(np.sum(np.asarray(recall) == 0)),
        "support": np.bincount(y, minlength=11).tolist(),
        "zero_true": int(np.sum(p[np.arange(len(y)), y] == 0)),
        "zero_side": int(np.sum(mass == 0)),
        "below_floor": int(np.sum(p < EPS)),
        "delta_official": delta,
        "known_side_correct": int(known.sum()),
        "known_side_loss": float(z[:, 2].mean()),
        "side_from_site_correct": int(np.sum((p[:, LEFT].sum(1) >= 0.5) == LEFT[y])),
        "mean_confidence": float(confidence.mean()),
        "top_ece10": float(np.abs(np.bincount(bins, weights=residual)).sum() / len(y)),
        "brier": float(np.square(p - np.eye(11)[y]).sum(1).mean()),
        "choices": np.bincount(first, minlength=11).tolist(),
    }


def collapse(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """按实际抽样单位加总行贡献，保留变量间的协方差。"""
    if groups.shape != (len(values),) or values.ndim != 2:
        raise ValueError("行与分组数不匹配")
    _, inverse = np.unique(groups, return_inverse=True)
    out = np.zeros((int(inverse.max()) + 1, values.shape[1]))
    np.add.at(out, inverse, values)
    return out


def class_means(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """估计各部位均值，杜绝检验时悄悄删除罕见类别。"""
    if not np.array_equal(np.unique(y), np.arange(11)):
        raise ValueError("缺类不允许改变标准化人群")
    return collapse(x, y) / np.bincount(y)[:, None]


def reference_weights(y: np.ndarray, prior: np.ndarray) -> dict[str, np.ndarray]:
    """固定真实支持数后给出不同目标人群，两侧分别重新归一。"""
    c = np.bincount(y, minlength=11) / len(y)
    u = np.ones(11) / 11
    return {
        "clinical": c,
        "uniform": u,
        "midpoint": (c + u) / 2,
        "development": prior,
        "left": c * LEFT / c[LEFT].sum(),
        "right": c * ~LEFT / c[~LEFT].sum(),
    }


def contributions(
    y: np.ndarray,
    clinical: np.ndarray,
    ys: np.ndarray,
    simulation: np.ndarray,
    case: np.ndarray,
    cell: np.ndarray,
    ref: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """构成项采用两域原始差减共同构成差。模拟每个实现先合并所有拍。"""
    if (
        ref.shape != (11,)
        or not np.isfinite(ref).all()
        or np.any(ref < 0)
        or abs(ref.sum() - 1) > 1e-12
        or len(cell) != len(np.unique(case))
        or clinical.shape != (len(y), 3)
        or simulation.shape != (len(ys), 3)
    ):
        raise ValueError("权重或诊断维度无效")
    if not all(np.array_equal(np.unique(a), np.arange(11)) for a in (y, ys)):
        raise ValueError("目标类别支持不足")
    a = clinical * (ref[y] / np.bincount(y)[y])[:, None]
    b = simulation * (ref[ys] / np.bincount(ys)[ys])[:, None]
    x = np.zeros((len(y) + len(ys), len(COLUMNS)))
    x[: len(y), :3] = a
    x[len(y) :, 3:6] = b
    x[:, 6:9] = x[:, :3] - x[:, 3:6]
    x[:, 9] = np.r_[clinical[:, 0] / len(y), -simulation[:, 0] / len(ys)]
    x[:, 10] = x[:, 9] - x[:, 6]
    x[:, 11] = 2 * x[:, 8] - x[:, 9]
    if np.abs((x[:, 9] - x[:, 10] - x[:, 7] - x[:, 8]).sum()) > 1e-11:
        raise ValueError("差距分解不闭合")
    patient_rows = np.vstack([x[: len(y)], collapse(x[len(y) :], case)])
    return patient_rows, np.r_[y, np.unique(cell, return_inverse=True)[1] + 11]


def welch(
    estimates: np.ndarray,
    parts: np.ndarray,
    sizes: np.ndarray,
    level: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按 Welch–Satterthwaite 近似合并独立层，末轴为各层的方差贡献。"""
    if (sizes < 2).any() or not np.isfinite(parts).all() or (parts < 0).any():
        raise ValueError("需每层至少两个独立重复及非负有限方差")
    variance = parts.sum(-1)
    denominator = (parts**2 / (sizes - 1)).sum(-1)
    df = np.divide(
        variance**2,
        denominator,
        out=np.full_like(variance, np.inf),
        where=denominator > 0,
    )
    se = np.sqrt(variance)
    h = t.ppf((1 + level) / 2, df) * se
    return se, df, estimates - h, estimates + h


def interval(x: np.ndarray, strata: np.ndarray, level: float = 0.95) -> list[dict]:
    """各行已乘目标权重，点估计是行和，方差按层求和。"""
    if (
        x.ndim != 2
        or len(x) == 0
        or not np.isfinite(x).all()
        or strata.shape != (len(x),)
        or not 0 < level < 1
    ):
        raise ValueError("区间输入无效")
    blocks = [x[strata == g] for g in np.unique(strata)]
    sizes = np.array(list(map(len, blocks)))
    if (sizes < 2).any():
        raise ValueError("有分层只有一例，无法估计方差")
    parts = np.stack([a.var(0, ddof=1) * len(a) for a in blocks], axis=1)
    estimate = x.sum(0)
    se, df, lo, hi = welch(estimate, parts, sizes, level)
    return [
        {
            "estimate": float(v),
            "lo": float(a),
            "hi": float(b),
            "se": float(e),
            "df": float(d) if np.isfinite(d) else None,
            "level": level,
        }
        for v, a, b, e, d in zip(estimate, lo, hi, se, df, strict=True)
    ]


def bootstrap(x: np.ndarray, strata: np.ndarray, n: int, seed: int) -> np.ndarray:
    """在每层独立重抽，整行共同进入，避免切开同一个人的各项损失。"""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, x.shape[1]))
    for k in np.unique(strata):
        rows = x[strata == k]
        draw = rng.integers(len(rows), size=(n, len(rows)))
        out += rows[draw].sum(axis=1)
    return out


def estimate(x: np.ndarray, strata: np.ndarray, names: Iterable[str]) -> dict:
    """把同组统计量映射到列名，供表图和复算共用。"""
    return dict(zip(names, interval(x, strata), strict=True))


def decomposition(
    y: np.ndarray,
    c: np.ndarray,
    ys: np.ndarray,
    m: np.ndarray,
    case: np.ndarray,
    cell: np.ndarray,
    prior: np.ndarray,
    *,
    resample: bool = False,
) -> dict:
    """给出固定临床构成的主分解和各参考人群的敏感性结果。"""
    result = {}
    for name, r in reference_weights(y, prior).items():
        x, g = contributions(y, c, ys, m, case, cell, r)
        row = estimate(x, g, COLUMNS)
        if name == "clinical":
            joint = interval(x[:, [9, 11]], g, level=0.975)
            row["joint"] = {"raw_gap": joint[0], "dominance": joint[1]}
            if resample:
                b = bootstrap(x[:, [9, 11]], g, 5000, 60113)
                row["bootstrap"] = np.quantile(b, [0.0125, 0.9875], axis=0).T.tolist()
        result[name] = row
    return result
