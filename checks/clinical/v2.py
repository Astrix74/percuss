"""将主模型和只看 V2 的一元逻辑回归在同一批试验病人上配对比较。

由 uv run python -m checks inference 调用，在终端打印比较结果。
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from percuss.data.pilot import Pilot
from percuss.infer.calibrate import PilotScores
from percuss.metrics.bootstrap import RESAMPLE_SEED, paired_auc_interval, paired_samples

DRAWS = 4000
COUNTS = {
    "correct": "总答对人数",
    "correct_left": "左侧答对人数",
    "correct_right": "右侧答对人数",
    "confident": "有八成以上把握的人数",
    "confident_correct": "有把握且答对的人数",
    "confident_left_as_right": "有把握地将左侧判成右侧的人数",
}


def v2_fraction(ectopic: np.ndarray) -> np.ndarray:
    """八个独立导联中第四路为 V2，沿用复核脚本的峰值与峰峰值之比。"""
    lead = ectopic[:, 3]
    peak = lead.max(axis=1)
    return peak / np.maximum(peak - lead.min(axis=1), 1e-6)


def v2_probabilities(fraction: np.ndarray, left: np.ndarray) -> np.ndarray:
    """逐人留一拟合逻辑回归，留出者只提供待预测的 V2 占比。"""
    probability = np.empty(len(left))
    features = fraction[:, None]
    for i in range(len(left)):
        keep = np.arange(len(left)) != i
        # alpha 是复核脚本所用 C = 1000 的倒数。
        model = LogisticRegression(alpha=0.001).fit(features[keep], left[keep])
        probability[i] = model.predict_proba(features[i : i + 1])[0, 1]
    return probability


def outcomes(scores: np.ndarray, left: np.ndarray) -> dict[str, np.ndarray]:
    """保留每人的答对与把握情况，便于两种方法逐人相减。"""
    guess = scores >= 0.5
    confident = np.maximum(scores, 1 - scores) >= 0.8
    correct = guess == left
    return {
        "correct": correct,
        "correct_left": correct & left,
        "correct_right": correct & ~left,
        "confident": confident,
        "confident_correct": confident & correct,
        "confident_left_as_right": confident & left & ~guess,
    }


def compare_v2(main: PilotScores, pilot: Pilot) -> dict:
    """用原始分数比较 AUC，用留一概率比较损失和人数，差值都取主模型减去对照。"""
    left = pilot.left
    raw = v2_fraction(pilot.ectopic)
    scores = v2_probabilities(raw, left)
    draws = paired_samples(left, DRAWS)
    auc = np.asarray(roc_auc_score(left, raw)).item()
    metrics = {
        "raw_auc": {
            "main": main.metrics["raw_auc"],
            "v2": auc,
            "difference": main.metrics["raw_auc"] - auc,
            "ci95": list(paired_auc_interval(left, main.raw_left, raw, draws)),
        }
    }
    control_loss = -np.log(np.where(left, scores, 1 - scores))
    a, b = outcomes(main.left, left), outcomes(scores, left)
    for key in ("side_loss", *COUNTS):
        if key == "side_loss":
            first, second = main.side_losses, control_loss
            delta = (first - second)[draws].mean(axis=1)
            one, two = float(first.mean()), float(second.mean())
        else:
            first, second = a[key], b[key]
            delta = (first.astype(int) - second)[draws].sum(axis=1)
            one, two = int(first.sum()), int(second.sum())
        metrics[key] = {
            "main": one,
            "v2": two,
            "difference": one - two,
            "ci95": np.quantile(delta, [0.025, 0.975]).tolist(),
        }
    return {
        "patients": len(left),
        "left": int(left.sum()),
        "right": int((~left).sum()),
        "bootstrap_samples": DRAWS,
        "bootstrap_seed": RESAMPLE_SEED,
        "metrics": metrics,
    }


def print_v2(result: dict) -> None:
    """并排列出八项指标，对照表中的 AUC 使用未经校准的分数。"""
    print(
        f"主模型与只看 V2 的配对比较，共 {result['patients']} 人，"
        f"左侧 {result['left']} 人、右侧 {result['right']} 人。"
        f"重抽 {result['bootstrap_samples']} 次，差值为主模型减去对照，不影响判定。"
    )
    print("| 指标 | 主模型 | 只看 V2 | 配对差 | 95% 区间 |")
    print("|---|---:|---:|---:|---|")
    names = {"raw_auc": "原始 AUC", "side_loss": "留一左右对数损失", **COUNTS}
    for key, name in names.items():
        m = result["metrics"][key]
        low, high = m["ci95"]
        fmt = "g" if key in COUNTS else ".6f"
        print(
            f"| {name} | {m['main']:{fmt}} | {m['v2']:{fmt}} | "
            f"{m['difference']:+{fmt}} | [{low:+{fmt}}, {high:+{fmt}}] |"
        )
