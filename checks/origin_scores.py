"""汇总留出概率，在每人五次损失取平均后按人配对重抽。"""

from pathlib import Path

import numpy as np

from checks.origin_models import SHUFFLES, VARIANTS
from checks.pairs import within_auc
from percuss.infer.locate import region
from percuss.learn.data import Dataset, Labels
from percuss.learn.validation import folds
from percuss.metrics.bootstrap import Sample, interval, weights
from percuss.run import save

REPEATS = 5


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


def report_counts(values: dict[str, np.ndarray], y: Labels) -> dict[str, float]:
    """按 0.5 判侧，逐人取累计概率首次达到八成的部位名单，再平均各分法。"""
    repeats = len(values["side"]) // len(y.side)
    left = np.tile(y.side == 0, repeats)
    side = values["side"]
    correct = (side[:, 0] >= 0.5) == left
    sure = side.max(1) >= 0.8
    site = np.tile(y.site, repeats)
    prob = values["site"][site >= 0]
    lists = [region(p) for p in prob]
    covered = [t in group for t, group in zip(site[site >= 0], lists, strict=True)]
    claim = [p[group].sum() for p, group in zip(prob, lists, strict=True)]
    return {
        "left_correct": int((correct & left).sum()) / repeats,
        "right_correct": int((correct & ~left).sum()) / repeats,
        "confident": int(sure.sum()) / repeats,
        "confident_correct": int((correct & sure).sum()) / repeats,
        "uncertain": int((~sure).sum()) / repeats,
        "uncertain_correct": int((correct & ~sure).sum()) / repeats,
        "covered": sum(covered) / repeats,
        "coverage": float(np.mean(covered)),
        "size": float(np.mean([len(group) for group in lists])),
        "claim": float(np.mean(claim)),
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


def posthoc(losses: dict[str, np.ndarray]) -> dict:
    """复算原报告两项事后检查。沿用当时的种子和一万次按人配对重抽。"""
    n = len(losses["procedure"])
    draws = np.random.default_rng(11).integers(0, n, (10000, n))
    result = {}
    for name in ("linear_calibrated", "control_mean"):
        diff = losses["procedure"] - losses[name]
        samples = np.r_[diff.mean(), diff[draws].mean(1)]
        result[name] = {"loss": interval(samples)}
    return result


def summarize(root: Path, out: Path, data: Dataset, names: list[str]) -> dict:
    """写出复算所需的数值数组，只返回汇总数字。"""
    y = data.labels.take(np.flatnonzero(data.test))
    results = {}
    counts = {}
    losses = {}
    known = y.site >= 0
    for name in names:
        values = collect(root, "folds", data, name, REPEATS)
        path = out / f"{name}.npz"
        if not path.exists():
            save(path, **values)
        results[name] = metrics(values, y)
        if name in ("procedure", "linear_calibrated", "control_mean"):
            p = values["site"].reshape(REPEATS, len(known), 11)
            losses[name] = loss(p[:, known], y.site[known])
        if name in ("linear", "package"):
            counts[name] = report_counts(values, y)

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
        "minus_candidate2": {name: paired(name, "candidate2") for name in VARIANTS},
        "procedure_minus_posthoc": posthoc(losses),
        "candidate2_minus_candidate1": paired("candidate2", "candidate1"),
        "candidate3_minus_candidate1": paired("candidate3", "candidate1"),
        "candidate4_minus_random": paired("candidate4", "founder_random"),
        "candidate4_minus_linear": paired("candidate4", "linear"),
    }
