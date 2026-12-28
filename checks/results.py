"""从公开原始记录重算真人成绩，与仓库里公布的汇总逐项比较。"""

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from checks.pairs import calibration
from percuss.anatomy.sites import DETAILED
from percuss.audit.controls import TRAINING, weight_path
from percuss.audit.worlds import audit_root
from percuss.bench.replay import paths, predictions
from percuss.bench.runner import BUILTIN
from percuss.bench.scoring import human_scores, site_order
from percuss.infer.folds import folds, predict
from percuss.metrics.bootstrap import interval
from percuss.study.records import Arrays, cohort, people
from percuss.study.scoring import score
from percuss.viewer import MODEL, verify

# 公布的数字来自双精度计算，拟合逻辑回归时不同环境可能在末几位有差别。
TOLERANCE = 1e-4


def seeds(x: np.ndarray, weights: list[Path]) -> np.ndarray:
    """逐个网络预测，第二维依次是五个种子或五折。"""
    return np.stack([predict(path, x) for path in weights], axis=1)


def predicted(rows: Arrays, models: dict[str, list[Path]]) -> Arrays:
    """只给检出早搏的人预测，其余人填零，由检出标志区分。"""
    found = rows["has_pvc"]
    result = {}
    for name, weights in models.items():
        x = rows["x"][found]
        if name == "pvc":
            x[:, 8:] = 0
        p = np.zeros((len(found), 5, 48), dtype=np.float32)
        p[found] = seeds(x, weights)
        result[name] = p
    return result


def controls(runs: Path) -> dict[str, list[Path]]:
    """六种训练方法的权重来自错误分析，没有跑过时返回空表。"""
    root = audit_root(runs)
    if not root.exists():
        return {}
    parts = folds(runs)
    models = {k: [weight_path(root, part, k) for part in parts] for k in TRAINING}
    return models if all(p.exists() for ps in models.values() for p in ps) else {}


def main_scores(train: Arrays, test: Arrays, runs: Path) -> dict:
    """随包模型与简单对照的成绩，有权重时再加六种训练方法的比较。"""
    packaged = {"seeds": [MODEL / f"model-{i}.safetensors" for i in range(5)]}
    train = {**train, **predicted(train, packaged)}
    test = {**test, **predicted(test, {**packaged, **controls(runs)})}
    return score(train, test, calibration())[0]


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
            "recognizes_sites": metrics["cover_minus_same_size"]["ci95"][0] > 0,
        }
    return {
        "patients": len(site),
        "detailed_patients": int(np.isin(site, DETAILED).sum()),
        "universal_failure": all(
            m["metrics"]["site_cover"]["ci95"][1] < 0.80 for m in models.values()
        ),
        "models": models,
    }


def leaves(value: object, name: str = "") -> Iterator[tuple[str, object]]:
    """把嵌套的汇总展开成“路径，数值”。"""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from leaves(item, f"{name}/{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from leaves(item, f"{name}/{i}")
    else:
        yield name, value


def compare(published: dict, computed: dict) -> tuple[int, list[str]]:
    """返回比较过的项数和不一致的路径，浮点数允许末位误差，其余必须相等。"""
    old, new = dict(leaves(published)), dict(leaves(computed))
    wrong = sorted(old.keys() ^ new.keys())
    for key in old.keys() & new.keys():
        a, b = old[key], new[key]
        if isinstance(a, float) and isinstance(b, (int, float)):
            same = abs(a - b) <= TOLERANCE
        else:
            same = a == b
        if not same:
            wrong.append(key)
    return len(old.keys() | new.keys()), wrong


def results(data: Path, runs: Path, archive: Path, diagnosis: Path) -> bool:
    """缺少本地训练产物的部分写明略过，其余全部一致才算通过。"""
    verify()
    train, test = cohort(data), people(archive, diagnosis)
    published = json.loads(Path("study/results.json").read_text())
    computed = main_scores(train, test, runs)
    if "training" not in computed:
        print("没有错误分析的权重，略过六种训练方法的比较。")
        del published["training"]
    pairs = [("主要成绩", published, computed)]
    models = model_scores(train, test, runs)
    if models is None:
        print("没有六种内置模型的权重，略过模型之间的比较。")
    else:
        published = json.loads(Path("study/bench-results.json").read_text())
        pairs.append(("六种模型", published, models))
    passed = True
    for title, old, new in pairs:
        total, wrong = compare(old, new)
        passed &= not wrong
        print(f"{title}共 {total} 项，{len(wrong)} 项与公布的数字不一致。")
        for key in wrong:
            print("  " + key)
    return passed
