"""按终考细则从固定预测打分。拟合组和考试组始终分开，区间固定所有预测。"""

import warnings

import numpy as np
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from percuss.anatomy.sites import DETAILED, PATCH_LEFT
from percuss.audit.controls import TRAINING
from percuss.infer.calibrate import Calibration, fit_logit
from percuss.metrics.bootstrap import Sample, interval, paired_samples, weights
from percuss.metrics.classification import (
    SITE_MATRIX,
    detailed,
    left_score,
    side_and_counts,
)
from percuss.signal.prepare import fraction, qrs_area
from percuss.study.records import Arrays

C_GRID = (0.0003, 0.001, 0.003, 0.01, 0.03)


def binary_sample(y: np.ndarray) -> Sample:
    """一次产生两类都有的 2000 次抽样，原样本放在首行。"""
    rows = paired_samples(y, 2000)
    counts = np.stack([np.bincount(i, minlength=len(y)) for i in rows])
    return Sample(np.vstack([np.ones(len(y)), counts]), np.arange(len(y)))


def loss(p: np.ndarray) -> np.ndarray:
    """仅在计算损失时截断真实类别的概率。"""
    return -np.log(p.clip(1e-6, 1 - 1e-6))


def logistic(
    x: np.ndarray, y: np.ndarray, test: np.ndarray, c: float, standardize: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """标准化只用拟合病人。另存换回原单位的截距和系数，供逐人复算。"""
    mean = np.zeros(x.shape[1])
    sd = np.ones(x.shape[1])
    if standardize:
        mean = x.mean(0)
        sd = x.std(0)
        sd = np.where(sd == 0, 1, sd)
        x = (x - mean) / sd
        test = (test - mean) / sd
    model = LogisticRegression(alpha=1 / c, solver="lbfgs", tol=1e-8, max_iter=10000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y)
    coefficients = model.coef_[0] / sd
    intercept = model.intercept_[0] - mean @ coefficients
    return model.predict_proba(test)[:, 1], np.r_[intercept, coefficients]


def control(
    x: np.ndarray, y: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray]:
    """将各折留出损失按人合并，按从小到大的 C 取第一个最低值。"""
    n = min(5, int(y.sum()), int((~y).sum()))
    cv = StratifiedKFold(n, shuffle=True, random_state=0)
    x = x.reshape(len(y), 640)
    test = test.reshape(len(test), 640)

    def objective(c: float) -> float:
        """折大小不同时，每个病人仍只占一份。"""
        out = np.empty(len(x))
        for train, held in cv.split(x, y):
            out[held], _ = logistic(x[train], y[train], x[held], c)
        return float(loss(np.where(y, out, 1 - out)).mean())

    best = min(C_GRID, key=objective)
    predicted, params = logistic(x, y, test, best)
    return predicted, best, params


def comparison(metrics: dict[str, Arrays], reference: str) -> dict:
    """对配对重抽逐次求差后再取区间。"""
    return {
        "methods": {
            k: {m: interval(v) for m, v in values.items()}
            for k, values in metrics.items()
        },
        "differences": {
            f"{k}_minus_{reference}": {
                m: interval(v - metrics[reference][m]) for m, v in values.items()
            }
            for k, values in metrics.items()
            if k != reference
        },
    }


def binary(y: np.ndarray, predictions: Arrays, raw: Arrays, reference: str) -> dict:
    """外壁和 V2 可分别指定排序用的原始分数和损失用的校准概率。"""
    sample = binary_sample(y)
    scores = {
        key: {
            "auc": sample.auc(y, raw.get(key, p)),
            "loss": sample.mean(loss(np.where(y, p, 1 - p))),
        }
        for key, p in predictions.items()
    }
    return {"n": len(y), "positive": int(y.sum()), **comparison(scores, reference)}


def primary(y: np.ndarray, p: np.ndarray, lr: np.ndarray, prior: np.ndarray) -> dict:
    """主要与敏感性分析共用同一对比较，正负方向始终为主模型减对照。"""
    result = binary(y, {"main": p, "logistic": lr, "prior": prior}, {}, "main")
    differences = {}
    for key, metric in (("logistic", "auc"), ("prior", "loss")):
        diff = result["differences"][key + "_minus_main"][metric]
        lo, hi = -diff["ci95"][1], -diff["ci95"][0]
        differences[metric] = {
            "estimate": -diff["estimate"],
            "ci95": [lo, hi],
            "conclusion": "没有看出差别"
            if lo <= 0 <= hi
            else ("主模型较高" if lo > 0 else "主模型较低"),
        }
    return {
        "n": len(y),
        "left": int(y.sum()),
        "methods": result["methods"],
        "main_minus_control": differences,
    }


def site_metrics(sample: Sample, site: np.ndarray, p: np.ndarray) -> Arrays:
    """按编号打破概率并列，取首次达到八成的最短前缀。"""
    order = np.argsort(-p, axis=1, kind="stable")
    ordered = np.take_along_axis(p, order, axis=1)
    size = 1 + (ordered.cumsum(1) < 0.8).sum(1)
    labels = np.searchsorted(DETAILED, site)
    rank = (order == labels[:, None]).argmax(1)
    return sample.means(
        {
            "loss": loss(p[np.arange(len(p)), labels]),
            "top3": rank < 3,
            "coverage": rank < size,
            "size": size,
        }
    )


def site_results(
    train_site: np.ndarray,
    site: np.ndarray,
    calibrated: np.ndarray,
    left: np.ndarray,
    folds: Arrays,
    individual: Arrays,
) -> tuple[dict, dict]:
    """细分部位只用十一类，六种训练都先逐折打分，再平均五个指标值。"""
    keep = np.isin(site, DETAILED)
    y = site[keep]
    sample = Sample(weights(len(y)), np.arange(len(y)))
    counts = (train_site[:, None] == DETAILED).sum(0) + 1
    individual["counts_plus_one"] = counts
    prior = np.broadcast_to(counts / counts.sum(), (len(y), len(DETAILED)))
    models = {
        "main": detailed(calibrated[keep]),
        "counts": prior,
        "side_counts": side_and_counts(prior, left[keep]),
    }
    individual.update({f"sites_{key}": v for key, v in models.items()})
    values = {k: site_metrics(sample, y, p) for k, p in models.items()}
    report = {
        "n": len(y),
        "methods": {
            k: {m: interval(v) for m, v in d.items()} for k, d in values.items()
        },
        "differences": {
            f"main_minus_{k}": {
                m: interval(values["main"][m] - v) for m, v in values[k].items()
            }
            for k in ("counts", "side_counts")
        },
    }
    by_method = {}
    for method, p in folds.items():
        metrics = [
            site_metrics(sample, y, detailed(fold[keep])) for fold in p.swapaxes(0, 1)
        ]
        by_method[method] = {
            k: np.mean([d[k] for d in metrics], axis=0)
            for k in ("loss", "coverage", "size")
        }
    return report, by_method


def wall_ratio(p: np.ndarray) -> np.ndarray:
    """肺动脉瓣前窦与游离壁的未校准概率占右侧六部位的比例。"""
    sites = p @ SITE_MATRIX
    return (sites[:, 6] + sites[:, 11]) / sites[:, 6:12].sum(1)


def recalibrate(train: np.ndarray, y: np.ndarray, test: np.ndarray) -> np.ndarray:
    """小样本可能几乎完全分开，沿用相同的正则项，收紧收敛容差。"""
    x = logit(train.clip(1e-6, 1 - 1e-6))[:, None]
    z = logit(test.clip(1e-6, 1 - 1e-6))[:, None]
    return logistic(x, y, z, 1000, False)[0]


def wall(
    tx: np.ndarray,
    ts: np.ndarray,
    tp: np.ndarray,
    x: np.ndarray,
    site: np.ndarray,
    p: np.ndarray,
    individual: Arrays,
) -> dict:
    """外壁 AUC 的方向固定。只有排序和损失同时过关才准报告。"""
    tr = (ts >= 6) & (ts <= 11)
    keep = (site >= 6) & (site <= 11)
    y = np.isin(ts[tr], [6, 11])
    raw = wall_ratio(p[keep])
    lr, c, individual["parameters_wall_logistic"] = control(tx[tr], y, x[keep])
    lead, individual["parameters_wall_lead_i"] = logistic(
        qrs_area(tx[tr, :1]), y, qrs_area(x[keep, :1]), 1000
    )
    a, b = fit_logit(wall_ratio(tp[tr]), y)
    individual["parameters_wall_main"] = np.array([a, b])
    models = {
        "main": expit(a + b * logit(raw.clip(1e-6, 1 - 1e-6))),
        "prior": np.full(len(raw), y.mean()),
        "logistic": lr,
        "lead_i": lead,
    }
    individual["wall_raw"] = raw
    individual.update({f"wall_{k}": v for k, v in models.items()})
    out = binary(np.isin(site[keep], [6, 11]), models, {"main": raw}, "prior")
    out["C"] = c
    out["report"] = (
        out["methods"]["main"]["auc"]["ci95"][0] > 0.5
        and out["differences"]["main_minus_prior"]["loss"]["ci95"][1] < 0
    )
    return out


def simple(
    tx: np.ndarray, y: np.ndarray, x: np.ndarray, labels: np.ndarray, individual: Arrays
) -> dict:
    """V2 两条规则按原始比值排序，拟合损失时不标准化。"""

    def features(v: np.ndarray) -> Arrays:
        """对峰峰值和移行比的两个分母分别设下限。"""
        r = fraction(v[:, :8])
        return {"v2": r, "transition": r / fraction(v[:, 8:]).clip(1e-6)}

    train = features(tx)
    raw = features(x)
    prob = {}
    for k, v in raw.items():
        prob[k], individual["parameters_" + k] = logistic(
            train[k][:, None], y, v[:, None], 1000, False
        )
    individual.update(prob)
    return binary(labels, prob, raw, "v2")["methods"]


def confident(y: np.ndarray, p: np.ndarray) -> dict:
    """按把握取前一半，在真实左右两侧列出全猜右的成绩。"""
    keep = np.argsort(-np.maximum(p, 1 - p), kind="stable")[: (len(y) + 1) // 2]
    out = {}
    for name, side in (("left", True), ("right", False)):
        ix = keep[y[keep] == side]
        hit = int(((p[ix] >= 0.5) == side).sum())
        n = len(ix)
        out[name] = {
            "n": n,
            "correct": hit,
            "accuracy": hit / n if n else None,
            "always_right_correct": 0 if side else n,
            "always_right_accuracy": float(not side) if n else None,
        }
    return out


def learning(
    train: np.ndarray,
    y: np.ndarray,
    test: np.ndarray,
    labels: np.ndarray,
    full: np.ndarray,
) -> dict:
    """校准人数的区间来自不同拟合子集，终考病人始终不变。"""

    def scores(p: np.ndarray, prior: float) -> tuple[float, float]:
        """人数对照与校准使用同一子集。"""
        return float(loss(np.where(labels, p, 1 - p)).mean()), float(
            loss(np.where(labels, prior, 1 - prior)).mean()
        )

    out = {}
    for n in (10, 20, 40, 80):
        if n > len(y):
            out[str(n)] = None
            continue
        if n == len(y):
            main, prior = scores(full, float(y.mean()))
            out[str(n)] = {"draws": 1, "main": main, "prior": prior}
            continue
        rng = np.random.default_rng([20261228, n])
        draws = []
        while len(draws) < 500:
            idx = rng.choice(len(y), n, replace=False)
            idx.sort()
            target = y[idx]
            if target.all() or not target.any():
                continue
            draws.append(
                scores(recalibrate(train[idx], target, test), float(target.mean()))
            )
        out[str(n)] = {
            "draws": 500,
            **{
                k: {
                    "mean": float(v.mean()),
                    "ci95": np.quantile(v, [0.025, 0.975]).tolist(),
                }
                for k, v in zip(("main", "prior"), np.array(draws).T, strict=True)
            },
        }
    return out


def score(train: Arrays, test: Arrays, calibration: Calibration) -> tuple[dict, Arrays]:
    """返回汇总和逐人数组，逐人数组不得写入仓库。没有六种训练的概率时略过那一项。"""
    if np.intersect1d(train["ids"], test["ids"]).size:
        raise ValueError("拟合与考试名单重叠")
    tr = train["has_pvc"] & train["has_sinus"]
    tx = train["x"][tr].astype(float)
    ty = train["left"][tr]
    ts = train["site"][tr]
    tp = train["seeds"][tr].mean(1, dtype=float)
    ok = test["has_pvc"]
    complete = ok & test["has_sinus"]
    x = test["x"].astype(float)
    y = test["left"]
    site = test["site"][complete]
    raw = test["seeds"].mean(1, dtype=float)
    prior = np.full(len(y), ty.mean())
    lr = prior.copy()
    lr[ok], c, params = control(tx, ty, x[ok])
    calibrated = np.zeros_like(raw)
    calibrated[ok] = calibration.apply(raw[ok])
    left = prior.copy()
    left[ok] = calibrated[ok][:, PATCH_LEFT].sum(1)
    individual = {
        "ids": test["ids"],
        "parameters_logistic": params,
        "complete": complete,
        "calibrated": calibrated,
        "main": left,
        "logistic": lr,
        "prior": prior,
    }
    main = primary(y[complete], left[complete], lr[complete], prior[complete])
    main["C"] = c
    full = primary(y, left, lr, prior)
    full["missing"] = {
        k: {"pvc": int((~ok & mask).sum()), "sinus": int((ok & ~complete & mask).sum())}
        for k, mask in (("left", y), ("right", ~y))
    }
    folds = {k: test[k][complete].astype(float) for k in TRAINING if k in test}
    sites, training = site_results(
        ts, site, calibrated[complete], left[complete], folds, individual
    )
    labels = y[complete]
    sample = binary_sample(labels)
    for key, probs in folds.items():
        training[key]["auc"] = np.mean(
            [
                sample.auc(labels, fold[:, PATCH_LEFT].sum(1))
                for fold in probs.swapaxes(0, 1)
            ],
            axis=0,
        )
    summary = {
        "primary": main,
        "sensitivity": full,
        "wall": wall(tx, ts, tp, x[complete], site, raw[complete], individual),
        "sites": sites,
        "rules": simple(tx, ty, x[complete], labels, individual),
        "confident_half": confident(labels, left[complete]),
        "calibration": learning(
            left_score(tp), ty, left_score(raw[complete]), labels, left[complete]
        ),
        "reference": {"Doste": 0.86, "n": 334, "note": "测试人群不同，不能直接比高低"},
    }
    if folds:
        summary["training"] = comparison(training, "x2")
    return summary, individual
