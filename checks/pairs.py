"""从五折考试和可选的终考留档生成两页共用的部位比较汇总。"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from percuss.anatomy.sites import DETAILED, NAMES, PATCH_SITE
from percuss.infer.calibrate import Calibration
from percuss.infer.folds import split_cases
from percuss.metrics.bootstrap import RESAMPLE_SEED, RESAMPLES
from percuss.metrics.classification import SITE_MATRIX, side
from percuss.simulate.library import assignments
from percuss.viewer import MODEL, verify

OUTPUT = MODEL.parent / "pairs.json"
TRAIN = Path("runs/library-layerspeed-v4/train-4500-paired")
SITES = [NAMES[i] for i in DETAILED]
GROUPS = ("一左一右", "同在左侧", "同在右侧")


def calibrated(probability: np.ndarray) -> np.ndarray:
    """与单人报告使用同一份校准参数，再将同部位分块的概率相加。"""
    with np.load(MODEL / "calibration.npz") as z:
        calibration = Calibration(
            float(z["intercept"]),
            float(z["slope"]),
            float(z["temperature"]),
            z["weights"],
        )
    return calibration.apply(probability) @ SITE_MATRIX


def auc(
    prob: np.ndarray,
    site: np.ndarray,
    a: int,
    b: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """只用两处的对数概率比计算秩和。首项是原样本，其后按部位分别有放回重抽。"""
    groups = []
    for label in (a, b):
        rows = prob[site == label]
        if not len(rows):
            raise ValueError("比较的两个部位都必须有样本。")
        score = np.log(rows[:, a] / rows[:, b])
        if rng is not None:
            score = np.vstack([score, rng.choice(score, size=(RESAMPLES, len(score)))])
        groups.append(score)
    n, m = (v.shape[-1] for v in groups)
    ranks = rankdata(np.concatenate(groups, axis=-1), axis=-1)
    return np.atleast_1d((ranks[..., :n].mean(axis=-1) - (n + 1) / 2) / m)


def eligible(people: dict) -> list[str]:
    """保留至少十人的部位，并沿用终考十一类的顺序。"""
    return [name for name in SITES if people[name] >= 10]


def human(folder: Path) -> dict:
    """读取两类心跳都检出的记录，先平均五个网络的答案，再计算分层重抽区间。"""
    with (
        np.load(folder / "beats.npz") as beats,
        np.load(folder / "labels.npz") as labels,
        np.load(folder / "raw.npz") as raw,
    ):
        pvc, sinus = beats["has_pvc"], beats["has_sinus"]
        site, seeds = labels["site"], raw["seeds"]
    if (
        site.ndim != 1
        or pvc.shape != site.shape
        or sinus.shape != site.shape
        or seeds.shape != (len(site), 5, 48)
    ):
        raise ValueError("终考留档的心跳、部位和五个网络的预测形状不符。")
    keep = pvc.astype(bool) & sinus.astype(bool)
    site = site[keep]
    prob = calibrated(seeds[keep].mean(axis=1, dtype=float))
    people = {NAMES[i]: int(np.sum(site == i)) for i in DETAILED}
    pairs = []
    rng = np.random.default_rng(RESAMPLE_SEED)
    for a, b in combinations(eligible(people), 2):
        scores = auc(prob, site, NAMES.index(a), NAMES.index(b), rng)
        low, high = np.quantile(scores[1:], [0.025, 0.975])
        pairs.append(
            {
                "a": a,
                "b": b,
                "real": round(float(scores[0]), 4),
                "low": round(float(low), 4),
                "high": round(float(high), 4),
            }
        )
    return {"people": people, "pairs": pairs}


def simulations(root: Path, sites: list[str]) -> dict:
    """逐折验证心脏、躯干和训练名单，只平均五次独立考试的 AUC。"""
    cases = assignments(4500)
    hearts = np.array([c.heart for c in cases])
    torsos = np.array([c.torso for c in cases])
    scores = {pair: [] for pair in combinations(sites, 2)}
    for fold in range(5):
        training, exam = split_cases(hearts, torsos, fold)
        with np.load(root / f"fold-{fold}" / "exam.npz") as z:
            for field, expected in [
                ("training", training),
                ("exam", exam),
                ("heart", hearts[exam]),
                ("torso", torsos[exam]),
            ]:
                if not np.array_equal(z[field], expected):
                    raise ValueError(f"第 {fold} 折的 {field} 与训练和考试分组不符。")
            prob = calibrated(z["probability"])
            site = PATCH_SITE[z["labels"]]
        for (a, b), values in scores.items():
            values.append(auc(prob, site, NAMES.index(a), NAMES.index(b))[0])
    return {pair: round(float(np.mean(values)), 4) for pair, values in scores.items()}


def groups(pairs: list[dict]) -> list[dict]:
    """按两处的左右归属分组，用发布表中的同一组数字计算中位数。"""
    left = side(np.arange(len(NAMES)))
    buckets: list[list[dict]] = [[], [], []]
    for row in pairs:
        a, b = left[NAMES.index(row["a"])], left[NAMES.index(row["b"])]
        buckets[0 if a != b else 1 if a else 2].append(row)
    result = []
    for name, rows in zip(GROUPS, buckets, strict=True):
        item = {"name": name, "count": len(rows)}
        for key in ("simulated", "real"):
            item[key] = (
                round(float(np.median([r[key] for r in rows])), 4) if rows else None
            )
        result.append(item)
    return result


def validate(data: dict) -> None:
    """写出前限定所有键、行数和标量类型，拒绝夹带逐人字段或数组。"""
    if set(data) != {"people", "sites", "pairs", "groups"} or set(
        data["people"]
    ) != set(SITES):
        raise ValueError("只允许写入十一类部位和比较汇总。")
    if not all(type(n) is int and n >= 0 for n in data["people"].values()):
        raise ValueError("各部位人数必须是非负整数。")
    sites = eligible(data["people"])
    if (
        data["sites"] != sites
        or len(data["pairs"]) != len(sites) * (len(sites) - 1) // 2
    ):
        raise ValueError("部位或比较数量与人数不符。")
    for row, (a, b) in zip(data["pairs"], combinations(sites, 2), strict=True):
        if set(row) != {"a", "b", "real", "low", "high", "simulated"} or (
            row["a"],
            row["b"],
        ) != (a, b):
            raise ValueError("每对只能保存两个部位名称和四项统计。")
        if (
            not all(
                type(row[k]) in (float, int) and 0 <= row[k] <= 1
                for k in ("real", "simulated", "low", "high")
            )
            or row["low"] > row["high"]
        ):
            raise ValueError("AUC 和区间端点必须是零到一之间的单个数值。")
    if data["groups"] != groups(data["pairs"]):
        raise ValueError("三组汇总与逐对比较不一致。")


def generate(source: dict, root: Path) -> dict:
    """保留已发布的真人统计，只重新计算模拟结果和分组汇总。"""
    sites = eligible(source["people"])
    simulated = simulations(root, sites)
    pairs = [
        {**row, "simulated": simulated[row["a"], row["b"]]} for row in source["pairs"]
    ]
    return {
        "people": source["people"],
        "sites": sites,
        "pairs": pairs,
        "groups": groups(pairs),
    }


def main() -> None:
    """默认只更新模拟结果，只有显式给出留档目录时才重算真人汇总。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exam", type=Path, help="从指定的终考留档目录重新计算真人汇总。"
    )
    args = parser.parse_args()
    verify()
    source = human(args.exam) if args.exam else json.loads(OUTPUT.read_text())
    data = generate(source, TRAIN)
    validate(data)
    OUTPUT.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    print(f"已将 {len(data['pairs'])} 对部位的汇总写入 {OUTPUT.name}。")


if __name__ == "__main__":
    main()
