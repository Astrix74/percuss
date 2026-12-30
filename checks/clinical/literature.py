"""按两份事后方案，在相同病例上比较公开公式和模拟训练的左右分类器。

运行 uv run python -m checks literature 或 literature-svm 写入 runs/check/ 下的同名 JSON。
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

from checks.published import check
from percuss.anatomy.sites import PATCH_LEFT
from percuss.infer.bundle import MODEL, calibration, verify
from percuss.infer.folds import predict
from percuss.metrics.formulas import rules
from percuss.run import write_json
from percuss.simulate.library import Library, current_library, load_library
from percuss.study.records import people

SEED = 20261229


def summarize(y: np.ndarray, score: np.ndarray, correct: np.ndarray) -> dict:
    """左侧为阳性，单侧样本不报告 AUC 或平衡准确率。"""
    left = float(correct[y].mean()) if y.any() else None
    right = float(correct[~y].mean()) if (~y).any() else None
    both = left is not None and right is not None
    return {
        "left_correct": int(correct[y].sum()),
        "right_correct": int(correct[~y].sum()),
        "accuracy": float(correct.mean()) if len(y) else None,
        "sensitivity": left,
        "specificity": right,
        "balanced": (left + right) / 2
        if left is not None and right is not None
        else None,
        "auc": float(np.asarray(roc_auc_score(y, score)).item()) if both else None,
    }


def compare(y: np.ndarray, p: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    """用同一组人评分。按左右分层重抽两种方法是否答对的逐人差，不重拟合。"""
    if not (y.shape == p.shape == score.shape and np.isfinite(p).all()):
        raise ValueError("配对样本不一致或模型输出无效")
    valid = np.isfinite(score)
    y, p, score = y[valid], p[valid], score[valid]
    a, b = (p >= 0.5) == y, (score >= threshold) == y
    model, rule = summarize(y, p, a), summarize(y, score, b)
    ci = delta = None
    if y.any() and (~y).any():
        delta = model["balanced"] - rule["balanced"]
        rng = np.random.default_rng(SEED)
        diff = a.astype(float) - b
        samples = [rng.choice(diff[m], (2000, int(m.sum()))).mean(1) for m in (y, ~y)]
        ci = np.percentile(np.mean(samples, axis=0), [2.5, 97.5]).tolist()
    return {
        "left": int(y.sum()),
        "right": int((~y).sum()),
        "missing": int((~valid).sum()),
        "model": model,
        "rule": rule,
        "difference": delta,
        "ci95": ci,
        "model_only": int((a & ~b).sum()),
        "rule_only": int((b & ~a).sum()),
    }


def features(waves: np.ndarray) -> np.ndarray:
    """参考 Doste 等的十点表示。用差分能量估计边界，不使用作者的分段网络。"""
    if waves.ndim != 3 or waves.shape[1:] != (8, 40) or not np.isfinite(waves).all():
        raise ValueError("需要八路四十点有限波形")
    i, ii, *chest = waves.astype(float).transpose(1, 0, 2)
    x = np.stack([i, ii, ii - i, -(i + ii) / 2, i - ii / 2, ii - i / 2, *chest], axis=1)
    scale = np.abs(x).max((1, 2), keepdims=True)
    if np.any(scale == 0):
        raise ValueError("早搏没有幅度")
    x /= scale
    energy = np.cumsum((np.diff(x, axis=2) ** 2).sum(1), axis=1)
    if np.any(energy[:, -1] == 0):
        raise ValueError("早搏波形没有变化")
    energy /= energy[:, -1:]
    start = (energy < 0.02).sum(1)
    stop = (energy < 0.98).sum(1) + 1
    t = np.linspace(start, stop, 10, axis=-1)[:, None]
    low = np.floor(t).astype(int)
    a = np.take_along_axis(x, low, axis=2)
    b = np.take_along_axis(x, np.ceil(t).astype(int), axis=2)
    return (a + (b - a) * (t - low)).reshape(len(waves), 120)


def training_indices(group: int | None) -> np.ndarray:
    """沿用案例库的 CT 及躯干排列，让两种心脏数量下的训练拍数相同。"""
    grid = np.arange(4 * 520).reshape(4, 26, 20)
    if group is None:
        return grid[0, :12, :16].ravel()
    return grid[:, :12, 4 * group : 4 * group + 4].ravel()


def svm(bank: Library, x: np.ndarray, group: int | None) -> np.ndarray:
    """使用 2496 拍模拟早搏，训练固定参数的径向基核支持向量机。"""
    indices = training_indices(group)
    sites = bank.site[indices, :26]
    if (
        len(np.unique(bank.heart[indices])) != (16 if group is None else 4)
        or len(np.unique(bank.torso[indices])) != 12
        or not np.all(sites == np.repeat(np.arange(13), 2))
    ):
        raise ValueError("案例库与 SVM 比较方案不符")
    train = features(bank.ectopic[indices, :26:2].reshape(-1, 8, 40))
    y = sites[:, ::2].ravel() < 6
    model = SVC(C=1, gamma="scale", kernel="rbf").fit(train, y)
    return model.decision_function(x)


def reference(with_svm: bool) -> dict:
    """按本次执行范围选取存档，基础比较不依赖模拟案例库。"""
    expected = json.loads(Path("docs/research/comparisons.json").read_text())
    if not with_svm:
        del expected["protocols"]["svm-plan"], expected["mean_four"]
        expected["comparisons"] = {
            k: v for k, v in expected["comparisons"].items() if not k.startswith("SVM_")
        }
    return expected


def literature(runs: Path, archive: Path, diagnosis: Path, with_svm: bool) -> bool:
    """复现历史左右计数后执行比较。只写方案校验值、分母和汇总。"""
    verify()
    rows = people(archive, diagnosis)
    ok = rows["has_pvc"] & rows["has_sinus"]
    x, y = rows["x"][ok], rows["left"][ok]
    predictions = [predict(MODEL / f"model-{i}.safetensors", x) for i in range(5)]
    prob = calibration().apply(np.stack(predictions, axis=1).mean(1, dtype=float))
    p = prob[:, PATCH_LEFT].sum(1)
    if (len(ok), len(y), y.sum(), (p[y] >= 0.5).sum(), (p[~y] < 0.5).sum()) != (
        250,
        234,
        52,
        35,
        180,
    ):
        raise ValueError("没有复现原检验人数和左右正确数，停止比较")
    index, transition, v3 = rules(x)
    comparisons = {
        "Yoshida": compare(y, p, -index, -1.5),
        "Betensky": compare(y, p, transition, 0.6),
        "Betensky_V3": compare(y[v3], p[v3], transition[v3], 0.6),
    }
    plans = ["comparison-plan"]
    if with_svm:
        plans.append("svm-plan")
        root, config = current_library(runs)
        if config["patients"] != 4500:
            raise ValueError("支持向量机比较需要正式的 4500 人库")
        bank = load_library(root)
        z = features(x[:, :8])
        for g in (None, 0, 1, 2, 3):
            key = "SVM_16" if g is None else f"SVM_4_{g + 1}"
            comparisons[key] = compare(y, p, svm(bank, z, g), 0)
    output = {
        "analysis": "post-hoc",
        "seed": SEED,
        "protocols": {
            n: hashlib.sha256(Path(f"docs/research/{n}.md").read_bytes()).hexdigest()
            for n in plans
        },
        "comparisons": comparisons,
    }
    if with_svm:
        output["mean_four"] = float(
            np.mean(
                [
                    v["rule"]["balanced"]
                    for k, v in comparisons.items()
                    if k.startswith("SVM_4_")
                ]
            )
        )
    path = runs / "check" / ("literature-svm.json" if with_svm else "literature.json")
    write_json(path, output)
    print("事后分析，按左右等权计算。原检验左右正确人数已复现。")
    for name, result in comparisons.items():
        print(
            name,
            "人数",
            result["left"] + result["right"],
            "模型",
            result["model"]["balanced"],
            "对照",
            result["rule"]["balanced"],
        )
    print("汇总已写入", path)
    return check("文献对照", reference(with_svm), output)
