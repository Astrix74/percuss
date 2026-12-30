"""从公开原始记录重算真人成绩，与仓库里公布的汇总逐项比较。

运行 uv run python -m checks results 在终端查看差异。
"""

import json
from pathlib import Path

import numpy as np

from checks.published import NUMBERS, check, rounded
from percuss.anatomy.sites import DETAILED, NAMES
from percuss.audit.controls import TRAINING, weight_path
from percuss.audit.worlds import audit_root
from percuss.bench.replay import paths, predictions
from percuss.bench.runner import BUILTIN
from percuss.bench.scoring import human_scores, site_order
from percuss.infer.bundle import MODEL, calibration, verify
from percuss.infer.folds import folds, predict
from percuss.metrics.bootstrap import Sample, interval, weights
from percuss.metrics.classification import detailed, left_score
from percuss.study.records import Arrays, cohorts
from percuss.study.scoring import score, site_metrics

# 名单按累计概率截断，这里取的几档只用来画可信程度的曲线。
LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def seeds(x: np.ndarray, weights: list[Path]) -> np.ndarray:
    """逐个网络预测，第二维依次是五个种子或五折。"""
    return np.stack([predict(path, x) for path in weights], axis=1)


def predicted(rows: Arrays, models: dict[str, list[Path]]) -> Arrays:
    """只给检出早搏的人预测，其余人填零，由检出标志区分。"""
    found = rows["has_pvc"]
    result = {}
    for name, files in models.items():
        x = rows["x"][found]
        if name == "pvc":
            x[:, 8:] = 0
        p = np.zeros((len(found), 5, 48), dtype=np.float32)
        p[found] = seeds(x, files)
        result[name] = p
    return result


def controls(runs: Path) -> dict[str, list[Path]]:
    """六种训练方法的权重来自错误分析，没有跑过时返回空表。"""
    root = audit_root(runs)
    if not (root / "models").is_dir():
        return {}
    parts = folds(runs)
    models = {k: [weight_path(root, part, k) for part in parts] for k in TRAINING}
    return models if all(p.exists() for ps in models.values() for p in ps) else {}


def main_scores(train: Arrays, test: Arrays, runs: Path) -> tuple[dict, dict]:
    """随包模型与简单对照的成绩，有权重时再加六种训练方法的比较。"""
    packaged = {"seeds": [MODEL / f"model-{i}.safetensors" for i in range(5)]}
    train = {**train, **predicted(train, packaged)}
    test = {**test, **predicted(test, {**packaged, **controls(runs)})}
    summary, individual = score(train, test, calibration())
    return summary, rounded(afterwards(test, individual))


def model_scores(train: Arrays, test: Arrays, runs: Path) -> dict | None:
    """六种内置模型各自五折打分，再与列出同样个数常见部位的对照比较。"""
    if not all(
        p.exists() for n in BUILTIN for i in range(5) for p in paths(runs, n, i)
    ):
        return None
    keep = test["has_pvc"] & test["has_sinus"]
    site, left = test["site"][keep], test["left"][keep]
    order = site_order(train["site"][train["has_pvc"]])
    models = {}
    for name in BUILTIN:
        probability = predictions(runs, name, test["x"][keep])
        values = human_scores(site, left, probability, order, compare_size=True)
        metrics = {key: interval(value) for key, value in values.items()}
        models[name] = {
            "metrics": metrics,
            "recognizes_sites": bool(metrics["cover_minus_same_size"]["ci95"][0] > 0),
        }
    return {
        "patients": len(site),
        "detailed_patients": int(np.isin(site, DETAILED).sum()),
        "universal_failure": all(
            m["metrics"]["site_cover"]["ci95"][1] < 0.80 for m in models.values()
        ),
        "models": models,
    }


def judged(left: np.ndarray, p: np.ndarray) -> dict:
    """左侧概率达到一半算判左，把握是左右概率中较大的一个。"""
    right = (p >= 0.5) == left
    sure = np.maximum(p, 1 - p) >= 0.8
    return {
        "correct": int(right.sum()),
        "left_correct": int(right[left].sum()),
        "right_correct": int(right[~left].sum()),
        "confident": int(sure.sum()),
        "confident_correct": int(right[sure].sum()),
    }


def reliability(site: np.ndarray, p: np.ndarray) -> dict:
    """换几档停止标准，比较名单自称的概率之和与实际包含真实部位的比例。"""
    order = np.argsort(-p, axis=1, kind="stable")
    total = np.take_along_axis(p, order, axis=1).cumsum(1)
    rank = (DETAILED[order] == site[:, None]).argmax(1)
    result = {}
    for level in LEVELS:
        size = 1 + (total[:, :-1] < level).sum(1)
        # 部位要整个列入，名单的概率之和通常略高于停止标准。
        claimed = total[np.arange(len(total)), size - 1]
        result[str(level)] = {
            "claimed": float(claimed.mean()),
            "coverage": float((rank < size).mean()),
            "size": float(size.mean()),
        }
    return result


def listed(site: np.ndarray, p: np.ndarray) -> dict:
    """候选名单的覆盖率、长度、损失，以及第一名的人数。"""
    sample = Sample(weights(len(site)), np.arange(len(site)))
    first = DETAILED[p.argmax(1)]
    common = int(np.bincount(first).argmax())
    return {
        **{k: interval(v) for k, v in site_metrics(sample, site, p).items()},
        "levels": reliability(site, p),
        "first_correct": int((first == site).sum()),
        "most_common_first": NAMES[common],
        "most_common_first_n": int((first == common).sum()),
        "most_common_first_correct": int(((first == common) & (site == common)).sum()),
    }


def afterwards(test: Arrays, individual: Arrays) -> dict:
    """看到结果以后才加的人数统计，用来说明校准改变了什么，不参与任何判断。"""
    keep = individual["complete"]
    left, site = test["left"][keep], test["site"][keep]
    raw = test["seeds"][keep].mean(1, dtype=float)
    known = np.isin(site, DETAILED)
    return {
        "sides": {
            "校准前": judged(left, left_score(raw)),
            "校准后": judged(left, individual["main"][keep]),
            "逻辑回归": judged(left, individual["logistic"][keep]),
            "只看 V2": judged(left, individual["v2"]),
        },
        "sites": {
            "校准前": listed(site[known], detailed(raw[known])),
            "校准后": listed(site[known], individual["sites_main"]),
        },
    }


def results(runs: Path, archive: Path, diagnosis: Path) -> bool:
    """缺少本地训练产物的部分写明略过，其余全部一致才算通过。"""
    verify()
    train, test = cohorts(archive, diagnosis)
    published = json.loads(Path("study/results.json").read_text())
    computed, later = main_scores(train, test, runs)
    if "training" not in computed:
        print("没有错误分析的权重，略过六种训练方法的比较。")
        del published["training"]
    numbers = json.loads(NUMBERS.read_text())["afterwards"]
    pairs = [("主要成绩", published, computed), ("后来补充的统计", numbers, later)]
    models = model_scores(train, test, runs)
    if models is None:
        print("没有六种内置模型的权重，略过模型之间的比较。")
    else:
        published = json.loads(Path("study/bench-results.json").read_text())
        pairs.append(("六种模型", published, models))
    # 先列出每一组的比较结果，再给出总的判断。
    outcomes = [check(*pair) for pair in pairs]
    return all(outcomes)
