"""按第一批的病人顺序和重抽权重计分，先求配对差再取区间。"""

from pathlib import Path

import numpy as np

from percuss.anatomy.sites import DETAILED, PATCH_SITE
from percuss.audit.mismatch import (
    Sample,
    cell,
    interval,
    model_metrics,
    side,
    wave_batch,
    weights,
)
from percuss.audit.worlds import ANGLES, WORLDS, Fold, audit_root
from percuss.bench.exam import EXAMS, pilot_data
from percuss.data.pilot import Pilot
from percuss.run import save

METRICS = {
    "site_cover": "覆盖率",
    "site_size": "范围个数",
    "site_loss": "部位损失",
    "site_top": "第一名答对",
    "side_auc": "左右 AUC",
    "side_top": "左右答对",
    "side_wrong": "自信错",
    "side_wrong_left": "真左自信错",
    "side_wrong_right": "真右自信错",
}
Scores = dict[str, np.ndarray]


def metrics(
    sample: Sample,
    prob: np.ndarray,
    site: np.ndarray,
    left: np.ndarray,
    target: np.ndarray,
) -> Scores:
    """第一批分真实侧报告自信错，这里同时给出两侧合计占全部心跳的比例。"""
    kept = prob[np.isin(site, DETAILED)][:, np.isin(PATCH_SITE, DETAILED)]
    if np.any(kept.sum(axis=1) == 0):
        raise ValueError("有心跳在 11 个细分部位上的概率全为零，无法归一评分")
    values = model_metrics(sample, prob, site, left, target)
    fraction = sample.mean(left)
    values["side_wrong"] = fraction * np.nan_to_num(values["side_wrong_left"]) + (
        1 - fraction
    ) * np.nan_to_num(values["side_wrong_right"])
    return {k: values[k] for k in METRICS}


def average(scores: list[Scores]) -> Scores:
    """保持每一列的重抽顺序，不能平均各自区间的端点。"""
    return {key: np.mean([s[key] for s in scores], axis=0) for key in METRICS}


def pilot_scores(
    pilot: Pilot, probabilities: list[np.ndarray], target: np.ndarray
) -> Scores:
    sample = Sample(weights(len(pilot.ids)), np.arange(len(pilot.ids)))
    values = average(
        [metrics(sample, p, pilot.site, pilot.left, target) for p in probabilities]
    )
    common = np.argsort(-target, kind="stable")[:4]
    keep = np.isin(pilot.site, DETAILED)
    values["common_four"] = sample.subset(keep).mean(np.isin(pilot.site[keep], common))
    values["uniform"] = np.full(len(sample.counts), np.log(11))
    return values


def comparison(
    drop: np.ndarray, size: np.ndarray, cnn_drop: np.ndarray, cnn_size: np.ndarray
) -> dict:
    """正的下降差表示比 cnn 少掉。范围约束看 17 个世界的平均个数差。"""
    gain = interval(cnn_drop - drop)
    extra = interval(size - cnn_size)
    return {
        "cover_gain": gain,
        "extra_sites": extra,
        "steadier": gain["estimate"] > 0
        and gain["ci95"][0] > 0
        and extra["estimate"] <= 0.5,
    }


def summarize(folder: Path, rows: dict[str, Scores]) -> dict:
    """各世界等权。留下按人配对的两列供以后接入的新模型直接比较。"""
    rows["mean17"] = average([rows[w] for w in WORLDS if w != "base"])
    baseline = rows["base"]["site_cover"]
    scores = {}
    for world, row in rows.items():
        scores[world] = {key: interval(v) for key, v in row.items()}
        if world != "pilot":
            scores[world]["drop"] = interval(baseline - row["site_cover"])
    drop = baseline - rows["mean17"]["site_cover"]
    size = rows["mean17"]["site_size"]
    result = {"name": folder.name, "scores": scores}
    if folder.name == "cnn":
        save(folder / "paired.npz", drop=drop, size=size)
    else:
        with np.load(folder.parent / "cnn/paired.npz", allow_pickle=False) as ref:
            result["vs_cnn"] = comparison(drop, size, ref["drop"], ref["size"])
    return result


def score(data: Path, runs: Path, parts: list[Fold], folder: Path) -> dict:
    root = audit_root(runs)
    pilot = pilot_data(data, runs)
    known = pilot.site[np.isin(pilot.site, DETAILED)]
    target = np.bincount(known, minlength=15) / len(known)
    n = sum(len(p.exam) for p in parts)
    sample = Sample(weights(n), np.repeat(np.arange(n), 40))
    original = np.concatenate(
        [wave_batch(root, "base", f)["site"] for f in parts]
    ).ravel()
    rows = {}
    for world in EXAMS:
        predictions = []
        for part in parts:
            path = folder / f"fold-{part.number}" / f"{world}.npz"
            with np.load(path, allow_pickle=False) as z:
                predictions.append(z["probability"])
        if world == "pilot":
            rows[world] = pilot_scores(pilot, predictions, target)
            continue
        # 操作、身体和传导改动保留起点。只有四次重新命名会改真值。
        if world in ANGLES:
            sites = np.concatenate(
                [wave_batch(root, world, f)["site"] for f in parts]
            ).ravel()
        else:
            sites = original
        rows[world] = metrics(
            sample, np.concatenate(predictions), sites, side(sites), target
        )
    return summarize(folder, rows)


def tables(cards: dict[str, dict], builtin: tuple[str, ...]) -> str:
    """独立汇总已完成的成绩单，外接模型不参加事前约定的六模型判断。"""
    lines = [
        "# 通用考场",
        "",
        (
            "比例用 0 到 1 表示。方括号为按病人配对重抽 2000 次的 95% 区间。"
            "自信错指左右判断有至少八成把握却答错，分母分别是全部、真左和真右的心跳。"
            "模拟按原考试比例合并五折，试验组每折先算指标再平均，只作描述。"
        ),
        "",
    ]
    if set(builtin) <= cards.keys():
        universal = all(
            cards[k]["scores"]["pilot"]["site_cover"]["ci95"][1] < 0.80 for k in builtin
        )
        lines.append(
            "试验组符合六种模型普遍失败的预定标准。"
            if universal
            else "试验组未达到六种模型普遍失败的预定标准。"
        )
        lines.append("")
    lines += [
        "## 与 cnn 比较",
        "",
        (
            "下降是零改动覆盖率减 17 个改动世界的平均覆盖率。少下降是 cnn 的下降减本模型的下降。"
            "范围差是本模型减 cnn，按同一批 17 个世界平均。"
        ),
        "",
        "| 模型 | 下降 | 少下降 | 范围差 | 更稳 |",
        "|---|---:|---:|---:|---|",
    ]
    for name, card in cards.items():
        drop = cell(card["scores"]["mean17"]["drop"])
        if name == "cnn":
            lines.append(f"| cnn | {drop} | — | — | 对照 |")
        else:
            vs = card["vs_cnn"]
            lines.append(
                f"| {name} | {drop} | {cell(vs['cover_gain'])} | {cell(vs['extra_sites'])} | {'是' if vs['steadier'] else '否'} |"
            )
    for name, card in cards.items():
        rows = card["scores"]
        pilot = rows["pilot"]
        lines += [
            "",
            f"## {name}",
            "",
            (
                f"试验组固定报四个常见部位的覆盖率为 {cell(pilot['common_four'])}，"
                f"均匀猜测的损失为 {pilot['uniform']['estimate']:.4f}。"
            ),
            "",
            "| 世界 | " + " | ".join(METRICS.values()) + " | 覆盖下降 |",
            "|---|" + "---:|" * (len(METRICS) + 1),
        ]
        for world in (*WORLDS, "mean17", "pilot"):
            row = rows[world]
            label = {"mean17": "17 个世界平均", "pilot": "试验组"}.get(world, world)
            values = [cell(row[key]) for key in METRICS]
            values.append(cell(row["drop"]) if world != "pilot" else "—")
            lines.append(f"| {label} | " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"
