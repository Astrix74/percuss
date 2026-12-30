"""分别生成互动页的 v4 部位比较和单人报告的交叉验证汇总。"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from percuss.anatomy.sites import DETAILED, NAMES, PATCH_SITE
from percuss.infer.bundle import MODEL, calibrated, verify
from percuss.infer.folds import predict, split_cases
from percuss.metrics.bootstrap import RESAMPLE_SEED, RESAMPLES, ratio
from percuss.metrics.classification import side
from percuss.simulate.library import assignments
from percuss.study.records import people

OUTPUT = Path("src/percuss/viewer") / "pairs.json"
PACKAGE = OUTPUT.with_name("origin-pairs.json")
TRAIN = Path("runs/library-layerspeed-v4/train-4500-paired")
SITES = [NAMES[i] for i in DETAILED]
GROUPS = ("一左一右", "同在左侧", "同在右侧")


def auc(
    prob: np.ndarray,
    site: np.ndarray,
    a: int,
    b: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """对同一个 v4 模型的预测计算秩和。首项是原样本，其后按部位分别重抽。"""
    groups = []
    for label in (a, b):
        rows = prob[site == label]
        if not len(rows):
            raise ValueError("比较的两个部位都必须有样本。")
        score = np.log(rows[:, a] / rows[:, b])
        if rng is not None:
            n = len(score)
            index = np.vstack([np.arange(n), rng.integers(n, size=(RESAMPLES, n))])
            score = score[index]
        groups.append(score)
    n, m = (v.shape[-1] for v in groups)
    ranks = rankdata(np.concatenate(groups, axis=-1), axis=-1)
    values = (ranks[..., :n].mean(axis=-1) - (n + 1) / 2) / m
    return np.atleast_1d(values)


def stratified_counts(
    site: np.ndarray,
    labels: list[int],
    rng: np.random.Generator,
    draws: int = RESAMPLES,
) -> np.ndarray:
    """在各部位内按人有放回重抽。首行是原样本，其余每行记录各人入样次数。"""
    counts = np.zeros((draws + 1, len(site)))
    counts[0] = 1
    for label in labels:
        members = np.flatnonzero(site == label)
        chosen = rng.choice(members, size=(draws, len(members)))
        np.add.at(counts[1:], (np.arange(draws)[:, None], chosen), 1)
    return counts


def within_auc(
    prob: np.ndarray,
    labels: np.ndarray,
    a: int,
    b: int,
    fold: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray:
    """按同一外折内的人对比较左右或两个部位，重复同折重复计数，并列得半分。"""
    first, second = labels == a, labels == b
    score = np.log(prob[:, :, a] / prob[:, :, b])
    x, y = score[:, first, None], score[:, None, second]
    same = fold[:, first, None] == fold[:, None, second]
    # 先按人对汇总历次得分与可比次数，再乘上两人的入样次数。
    points = (same * ((x > y) + 0.5 * (x == y))).sum(axis=0)
    totals = same.sum(axis=0)
    if not totals.any():
        raise ValueError("这两个部位没有同折留出的人对。")
    rows, cols = counts[:, first], counts[:, second]
    return ratio(((rows @ points) * cols).sum(1), ((rows @ totals) * cols).sum(1))


def eligible(people: dict) -> list[str]:
    """保留至少十人的部位，并沿用十一类的固定顺序。"""
    return [name for name in SITES if people[name] >= 10]


def human(archive: Path, diagnosis: Path) -> dict:
    """取两类心跳都检出的人，先平均五个网络的答案，再计算分层重抽区间。"""
    rows = people(archive, diagnosis)
    keep = rows["has_pvc"] & rows["has_sinus"]
    site = rows["site"][keep]
    seeds = [
        predict(MODEL / f"model-{i}.safetensors", rows["x"][keep]) for i in range(5)
    ]
    prob = calibrated(np.mean(seeds, axis=0, dtype=float))
    return comparisons(
        prob[..., DETAILED],
        np.where(np.isin(site, DETAILED), np.searchsorted(DETAILED, site), -1),
    )


def comparisons(
    prob: np.ndarray, site: np.ndarray, fold: np.ndarray | None = None
) -> dict:
    """互动页用同一个模型，单人报告只在各次留出的同一外折内比较。"""
    counts = {name: int(np.sum(site == i)) for i, name in enumerate(SITES)}
    pairs = []
    rng = np.random.default_rng(RESAMPLE_SEED)
    for a, b in combinations(eligible(counts), 2):
        i, j = SITES.index(a), SITES.index(b)
        scores = (
            auc(prob, site, i, j, rng)
            if fold is None
            else within_auc(
                prob, site, i, j, fold, stratified_counts(site, [i, j], rng)
            )
        )
        if not np.isfinite(scores).all():
            raise ValueError("重抽样本中没有同折留出的人对。")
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
    return {"people": counts, "pairs": pairs}


def package_summary(path: Path, archive: Path, diagnosis: Path) -> dict:
    """只读随包流程在外折留下的预测，按检验组行号与五种分法核对。"""
    from percuss.learn.records import dataset
    from percuss.learn.validation import folds

    data = dataset(archive, diagnosis)
    rows = np.flatnonzero(data.test)
    with np.load(path, allow_pickle=False) as z:
        if not np.array_equal(z["rows"], np.tile(rows, 5)) or not np.array_equal(
            z["repeat"], np.repeat(np.arange(5), len(rows))
        ):
            raise ValueError("留出预测的行号或分法不一致。")
        for r in range(5):
            for i, fold in enumerate(folds(data.test, r)):
                mask = (z["repeat"] == r) & (z["fold"] == i)
                if not np.array_equal(z["rows"][mask], fold.test):
                    raise ValueError("留出预测的外折不一致。")
        prob = z["site"].reshape(5, len(rows), 11)
        held_out = z["fold"].reshape(5, len(rows))
        if not (np.all(prob > 0) and np.allclose(prob.sum(-1), 1)):
            raise ValueError("十一部位概率无效。")
    source = comparisons(prob, data.labels.site[rows], held_out)
    return {
        **source,
        "sites": eligible(source["people"]),
        "groups": groups(source["pairs"], package=True),
    }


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


def groups(pairs: list[dict], *, package: bool = False) -> list[dict]:
    """按两处的左右归属分组，用发布表中的同一组数字计算中位数。"""
    left = side(np.arange(len(NAMES)))
    buckets: list[list[dict]] = [[], [], []]
    for row in pairs:
        a, b = left[NAMES.index(row["a"])], left[NAMES.index(row["b"])]
        buckets[0 if a != b else 1 if a else 2].append(row)
    result = []
    for name, rows in zip(GROUPS, buckets, strict=True):
        item = {"name": name, "count": len(rows)}
        for key in ("real",) if package else ("simulated", "real"):
            item[key] = (
                round(float(np.median([r[key] for r in rows])), 4) if rows else None
            )
        result.append(item)
    return result


def validate(data: dict, *, package: bool = False) -> None:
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
    metrics = (
        {"real", "low", "high"} if package else {"real", "low", "high", "simulated"}
    )
    for row, (a, b) in zip(data["pairs"], combinations(sites, 2), strict=True):
        if set(row) != {"a", "b"} | metrics or (
            row["a"],
            row["b"],
        ) != (a, b):
            raise ValueError("每对只能保存两个部位名称和统计值。")
        if (
            not all(type(row[k]) in (float, int) and 0 <= row[k] <= 1 for k in metrics)
            or row["low"] > row["high"]
        ):
            raise ValueError("AUC 和区间端点必须是零到一之间的单个数值。")
    if data["groups"] != groups(data["pairs"], package=package):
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
    """默认只更新模拟结果，同时给出两份公开文件时才重算真人汇总。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package",
        type=Path,
        help="指定随包流程的外折预测，只重算单人报告的真人比较。",
    )
    parser.add_argument("--archive", type=Path, help="指定原始心电图压缩包。")
    parser.add_argument("--diagnosis", type=Path, help="指定原始诊断表。")
    args = parser.parse_args()
    if bool(args.archive) != bool(args.diagnosis):
        parser.error("请同时指定 --archive 和 --diagnosis。")
    if args.package:
        if not args.archive:
            parser.error("随包流程需要两份公开原件。")
        data = package_summary(args.package, args.archive, args.diagnosis)
        validate(data, package=True)
        PACKAGE.write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )
        print(f"已将 {len(data['pairs'])} 对部位的交叉验证汇总写入 {PACKAGE.name}。")
        return
    verify()
    source = (
        human(args.archive, args.diagnosis)
        if args.archive
        else json.loads(OUTPUT.read_text())
    )
    data = generate(source, TRAIN)
    validate(data)
    OUTPUT.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    print(f"已将 {len(data['pairs'])} 对部位的汇总写入 {OUTPUT.name}。")


if __name__ == "__main__":
    main()
