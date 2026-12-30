"""汇总留出概率，在每人五次损失取平均后按人配对重抽。

由 uv run python -m checks origin 调用，更新 docs/research/origin-network.json。
"""

from itertools import combinations
from pathlib import Path

import numpy as np

from checks.origin.models import SHUFFLES, VARIANTS
from percuss.infer.locate import region
from percuss.learn.data import Dataset, Labels
from percuss.learn.validation import folds
from percuss.metrics.bootstrap import Sample, interval, weights
from percuss.metrics.pairs import SITES, eligible, stratified_counts, within_auc
from percuss.run import save

REPEATS = 5
POSTHOC_SEED = 11
POSTHOC_DRAWS = 10000


def collect(
    root: Path, phase: str, data: Dataset, name: str, repeats: int
) -> dict[str, np.ndarray]:
    """核对各折行号与概率，按分法、双拍总表行号两级排序。"""
    rows = np.flatnonzero(data.test)
    shape = (repeats, len(rows))
    prob = np.full((*shape, 11), np.nan)
    cut = np.full(shape, np.nan)
    indices = np.full(shape, -1)
    for r in range(repeats):
        for i, fold in enumerate(folds(data.test, r)):
            with np.load(
                root / phase / f"{r}-{i}" / f"{name}.npz", allow_pickle=False
            ) as z:
                if not np.array_equal(z["rows"], fold.test):
                    raise ValueError("外折行号和预定名单不一致。")
                pos = np.searchsorted(rows, fold.test)
                prob[r, pos] = z["prob"]
                cut[r, pos] = z["threshold"]
                indices[r, pos] = i
    if not (
        np.all(prob > 0)
        and np.allclose(prob.sum(2), 1, rtol=0, atol=1e-12)
        and np.all((cut >= 0) & (cut <= 1))
    ):
        raise ValueError("外折预测缺失或概率、分界线无效。")
    site = prob.reshape(-1, 11)
    return {
        "rows": np.tile(rows, repeats),
        "repeat": np.repeat(np.arange(repeats), len(rows)),
        "fold": indices.ravel(),
        "threshold": cut.ravel(),
        "side": np.column_stack((site[:, :5].sum(1), site[:, 5:].sum(1))),
        "site": site,
    }


def loss(prob: np.ndarray, y: np.ndarray) -> np.ndarray:
    """每行答案按真实标签取负对数，再在分法之间平均。"""
    return -np.log(prob[:, np.arange(len(y)), y]).mean(0)


def shuffled(root: Path, data: Dataset) -> dict:
    """核对第一种分法上打乱训练标签后的损失和同折频率损失。"""
    y = data.labels.site[data.test]
    known = y >= 0
    result = {}
    for name in ("frequency", *SHUFFLES):
        p = collect(root, "folds", data, name, 1)["site"]
        result[name] = float(loss(p[None, known], y[known]).mean())
    trials = [result[k] for k in SHUFFLES]
    return {
        "frequency": result["frequency"],
        "shuffled": trials[0],
        "trials": trials,
        "mean": float(np.mean(trials)),
    }


def list_counts(
    probabilities: np.ndarray, labels: np.ndarray, level: float
) -> dict[str, float]:
    """只在部位明确者中逐次生成最短名单，汇总覆盖率、长度和所列部位的概率之和。"""
    repeats = len(probabilities) // len(labels)
    site = np.tile(labels, repeats)
    prob = probabilities[site >= 0]
    lists = [region(p, level) for p in prob]
    covered = [t in group for t, group in zip(site[site >= 0], lists, strict=True)]
    claim = [p[group].sum() for p, group in zip(prob, lists, strict=True)]
    return {
        "covered": sum(covered) / repeats,
        "coverage": float(np.mean(covered)),
        "size": float(np.mean([len(group) for group in lists])),
        "claim": float(np.mean(claim)),
    }


def side_rates(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    """每次用左侧概率至少一半判左。先逐人平均命中，再按人重抽，两侧等权求平衡准确率。"""
    left = labels == 0
    correct = ((probabilities[:, 0].reshape(-1, len(left)) >= 0.5) == left).mean(0)
    sample = Sample(weights(len(left)), np.arange(len(left)))
    a = sample.subset(left).mean(correct[left])
    b = sample.subset(~left).mean(correct[~left])
    return {
        "left": interval(a),
        "right": interval(b),
        "balanced_accuracy": interval((a + b) / 2),
    }


def site_counts(labels: np.ndarray) -> dict:
    """按十一类的正式顺序列出部位人数，只知道左右者另列。"""
    return {
        "total": len(labels),
        "side_only": int((labels < 0).sum()),
        "sites": {name: int((labels == i).sum()) for i, name in enumerate(SITES)},
    }


def report_counts(values: dict[str, np.ndarray], y: Labels) -> dict[str, float]:
    """按 0.5 判侧，取累计达到八成的最短名单，再平均各分法。

    公布的 v4 只算一次，左右沿用全部 48 块按侧相加的概率，名单使用 11 类内归一的部位概率。
    """
    repeats = len(values["side"]) // len(y.side)
    left = np.tile(y.side == 0, repeats)
    side = values["side"]
    correct = (side[:, 0] >= 0.5) == left
    sure = side.max(1) >= 0.8
    return {
        "left_correct": int((correct & left).sum()) / repeats,
        "right_correct": int((correct & ~left).sum()) / repeats,
        "confident": int(sure.sum()) / repeats,
        "confident_correct": int((correct & sure).sum()) / repeats,
        "uncertain": int((~sure).sum()) / repeats,
        "uncertain_correct": int((correct & ~sure).sum()) / repeats,
        **list_counts(values["site"], y.site, 0.8),
    }


def calibration_error(
    sample: Sample, confidence: np.ndarray, hit: np.ndarray
) -> np.ndarray:
    """按首选概率等宽分十组，计算组内把握与命中率之差的加权绝对值。"""
    bins = np.minimum((confidence * 10).astype(int), 9)
    gaps = np.eye(10)[bins] * (confidence - hit)[:, None]
    return np.abs(sample.counts @ gaps).sum(1) / len(hit)


def metrics(values: dict[str, np.ndarray], y: Labels) -> dict[str, np.ndarray]:
    """对每种分法分别判断首选、前三和左右，保留每次重抽的配对结果。"""
    n = len(y.side)
    left = y.side == 0
    known = y.site >= 0
    truth = y.site[known]
    side = values["side"].reshape(-1, n, 2)
    site = values["site"].reshape(-1, n, 11)[:, known]
    cut = values["threshold"].reshape(-1, n)
    all_people = Sample(weights(n), np.arange(n))
    named = Sample(weights(len(truth)), np.arange(len(truth)))
    side_loss = loss(side, y.side)
    total = loss(site, truth)
    correct = ((side[:, :, 0] >= cut) == left).mean(0)
    sensitivity = all_people.subset(left).mean(correct[left])
    specificity = all_people.subset(~left).mean(correct[~left])
    rank = (np.argsort(-site, axis=2, kind="stable") == truth[None, :, None]).argmax(2)
    confidence = site.max(2)
    result = {
        "loss": named.mean(total),
        "side_named": named.mean(side_loss[known]),
        "conditional": named.mean(total - side_loss[known]),
        "side_loss": all_people.mean(side_loss),
        "auc": within_auc(
            side, y.side, 0, 1, values["fold"].reshape(-1, n), all_people.counts
        ),
        "left_correct": sensitivity * left.sum(),
        "right_correct": specificity * (~left).sum(),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "first": named.mean((rank == 0).mean(0)) * len(truth),
        "top3": named.mean((rank < 3).mean(0)) * len(truth),
        "confidence": named.mean(confidence.mean(0)),
        "ece": np.mean(
            [
                calibration_error(named, p, r == 0)
                for p, r in zip(confidence, rank, strict=True)
            ],
            axis=0,
        ),
        "brier": named.mean(((site - np.eye(11)[truth]) ** 2).sum(2).mean(0)),
    }
    return result


def compare(results: dict[str, dict[str, np.ndarray]], reference: str) -> dict:
    """以方法减对照的顺序计算配对差，负的损失差表示方法较好。"""
    return {
        name: {key: interval(v - results[reference][key]) for key, v in scores.items()}
        for name, scores in results.items()
    }


def selections(root: Path, name: str) -> dict:
    """把各外折选择的设置汇成次数，两个温度只报范围。"""
    selected = []
    for r in range(REPEATS):
        for i in range(5):
            with np.load(
                root / "folds" / f"{r}-{i}" / f"{name}.npz", allow_pickle=False
            ) as z:
                selected.append(z["settings"])
    values = np.stack(selected)
    if values.shape[1] == 1:
        return {
            "raw": int((values[:, 0] == 1).sum()),
            "repeated": int((values[:, 0] == 0).sum()),
        }
    options, counts = np.unique(
        values[:, [4, 1] if name == "candidate3" else [0, 1]],
        axis=0,
        return_counts=True,
    )
    return {
        "choices": [
            {
                **(
                    {"rate": float(s)} if name == "candidate3" else {"strength": int(s)}
                ),
                "epochs": int(e),
                "count": int(n),
            }
            for (s, e), n in zip(options, counts, strict=True)
        ],
        "side_temperature": [float(values[:, 2].min()), float(values[:, 2].max())],
        "site_temperature": [float(values[:, 3].min()), float(values[:, 3].max())],
    }


def verify_previous(root: Path, out: Path, data: Dataset, names: list[str]) -> None:
    """上一轮有预测时逐位核对整套数组，任何差异都在写入新成绩前报错。"""
    if not any((out / f"{name}.npz").exists() for name in names):
        return
    for name in names:
        current = collect(root, "folds", data, name, REPEATS)
        with np.load(out / f"{name}.npz", allow_pickle=False) as previous:
            for key, value in current.items():
                old = previous[key]
                if (
                    old.shape != value.shape
                    or old.dtype != value.dtype
                    or old.tobytes() != value.tobytes()
                ):
                    raise ValueError(f"{name} 的 {key} 与上一轮不一致。")
    print(f"{len(names)} 种方法的预测与上一轮逐位一致。", flush=True)


def posthoc(predictions: dict[str, np.ndarray], truth: np.ndarray, method: str) -> dict:
    """先把同一个人的各次结果取平均，再按人配对重抽。首选差以人数报告。"""
    n = len(truth)
    draws = np.random.default_rng(POSTHOC_SEED).integers(0, n, (POSTHOC_DRAWS, n))
    base = predictions[method]
    base_loss = loss(base, truth)
    result = {}
    controls = ["linear_calibrated", "control_mean"]
    if method == "package":
        controls.append("published_v4")
    for name in controls:
        control = predictions[name]
        diff = base_loss - loss(control, truth)
        samples = np.r_[diff.mean(), diff[draws].mean(1)]
        result[name] = {"loss": interval(samples)}
        if name == "published_v4":
            hits = (base.argmax(2) == truth).mean(0) - (
                control.argmax(2) == truth
            ).mean(0)
            result[name]["first"] = interval(np.r_[hits.sum(), hits[draws].sum(1)])
    return result


def separation(
    models: dict[str, np.ndarray], site: np.ndarray, fold: np.ndarray
) -> dict:
    """各部位对等权。所有方法、分法和部位对共用按部位分层的一次重抽。"""
    people = {name: int(np.sum(site == i)) for i, name in enumerate(SITES)}
    labels = [SITES.index(name) for name in eligible(people)]
    counts = stratified_counts(
        site, labels, np.random.default_rng(POSTHOC_SEED), POSTHOC_DRAWS
    )
    pairs = list(combinations(labels, 2))
    right = np.array([a >= 5 and b >= 5 for a, b in pairs])
    scores = {
        name: np.stack([within_auc(prob, site, a, b, fold, counts) for a, b in pairs])
        for name, prob in models.items()
    }

    def summary(keep: np.ndarray) -> dict:
        """先按部位对取均值，再从同次重抽的差值求区间。"""
        means = {name: rows[keep].mean(0) for name, rows in scores.items()}
        return {
            "pairs": int(keep.sum()),
            **{name: interval(v) for name, v in means.items()},
            **{
                f"package_minus_{name}": interval(means["package"] - means[name])
                for name in ("linear", "published_v4")
            },
        }

    return {"right": summary(right), "all": summary(np.ones_like(right))}


def summarize(
    root: Path,
    out: Path,
    data: Dataset,
    names: list[str],
    published_v4: dict[str, np.ndarray],
) -> dict:
    """写出复算所需的数值数组，只返回汇总数字。"""
    y = data.labels.take(np.flatnonzero(data.test))
    results = {}
    reports = {"published_v4": published_v4}
    known = y.site >= 0
    predictions = {"published_v4": published_v4["site"][None, known]}
    held_out = None
    for name in names:
        values = collect(root, "folds", data, name, REPEATS)
        path = out / f"{name}.npz"
        if not path.exists():
            save(path, **values)
        results[name] = metrics(values, y)
        if name in (
            "procedure",
            "linear_calibrated",
            "control_mean",
            "linear",
            "package",
        ):
            p = values["site"].reshape(REPEATS, len(known), 11)
            predictions[name] = p[:, known]
        if name in ("linear", "package"):
            reports[name] = values
            split = values["fold"].reshape(REPEATS, len(known))[:, known]
            if held_out is not None and not np.array_equal(split, held_out):
                raise ValueError("随包流程和线性模型的外折不一致。")
            held_out = split
    counts = {
        name: report_counts(reports[name], y)
        for name in ("linear", "package", "published_v4")
    }
    if held_out is None:
        raise ValueError("缺少随包流程的外折。")

    def paired(name: str, reference: str) -> dict:
        """沿用相同的按人重抽，直接比较两个指定做法。"""
        return {
            k: interval(v - results[reference][k]) for k, v in results[name].items()
        }

    return {
        "patients": len(y.side),
        "left": int((y.side == 0).sum()),
        "right": int((y.side == 1).sum()),
        "named": int((y.site >= 0).sum()),
        "fallback": data.fallback,
        "repeats": REPEATS,
        "selected": {
            k: selections(root, k)
            for k in (
                "candidate1",
                "candidate2",
                "candidate3",
                "candidate4",
                "founder_random",
                *VARIANTS,
            )
        },
        "methods": {
            name: {key: float(v[0]) for key, v in scores.items()}
            for name, scores in results.items()
        },
        "minus_linear": compare(results, "linear"),
        "report_counts": counts,
        "coverage_curve": {
            name: {
                str(level): list_counts(values["site"], y.site, level / 100)
                for level in (50, 60, 70, 80, 90, 95)
            }
            for name, values in reports.items()
        },
        "report_sides": {
            name: side_rates(values["side"], y.side) for name, values in reports.items()
        },
        "site_counts": {
            "pilot": site_counts(data.labels.site[~data.test]),
            "test": site_counts(y.site),
        },
        "minus_candidate2": {name: paired(name, "candidate2") for name in VARIANTS},
        "procedure_minus_posthoc": posthoc(predictions, y.site[known], "procedure"),
        "package_posthoc": posthoc(predictions, y.site[known], "package"),
        "separation": separation(
            {k: predictions[k] for k in ("package", "linear", "published_v4")},
            y.site[known],
            held_out,
        ),
        "candidate2_minus_candidate1": paired("candidate2", "candidate1"),
        "candidate3_minus_candidate1": paired("candidate3", "candidate1"),
        "candidate4_minus_random": paired("candidate4", "founder_random"),
        "candidate4_minus_linear": paired("candidate4", "linear"),
    }
