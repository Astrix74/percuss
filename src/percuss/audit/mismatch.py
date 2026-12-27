"""比较第九节的单折网络、只看 V2 和各世界的形态偏差，区间始终按人配对。"""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression

from percuss.anatomy.sites import DETAILED, patches
from percuss.audit.worlds import (
    ANGLES,
    WORLDS,
    Fold,
    audit_root,
    folds,
    inputs,
    make_waves,
    naming,
    predict,
    verify_zero,
)
from percuss.data.pilot import Pilot, read_pilot
from percuss.infer.calibrate import SITE_MATRIX, detailed, left_score
from percuss.infer.library import current_library, load_library
from percuss.infer.training import exam_inputs, pilot_inputs
from percuss.physics.simulation import PHYSICS_VERSION, collect
from percuss.run import save, write_json
from percuss.signal.prepare import duration, qrs_area

TRAINING = {"x0": 0, "x1": 1, "x2": 2, "x3": 3, "pvc": 2, "body": 2}


def weight_path(root: Path, part: Fold, method: str) -> Path:
    """只有 2 倍双心跳的正式模型从原目录读取。"""
    if method == "x2":
        return part.weight
    return root / "models" / method / f"{method}-fold-{part.number}.safetensors"


def fit_one(runs: Path, part: Fold, method: str) -> None:
    """按该折训练编号构造输入，单一身体也用该折原来的分块中心。"""
    from percuss.infer.network import train

    root = audit_root(runs)
    if method == "x2":
        raise ValueError("不得重训正式模型")
    path = weight_path(root, part, method)
    if path.exists():
        return
    tr = part.training
    if method == "body":
        body = collect(root / "one_body", tr)
        y = patches(body["position"], body["site"], part.centers)
        x = inputs(body["ectopic"], body["sinus"])
    else:
        library = load_library(current_library(runs)[0])
        with np.load(part.folder / "atlas.npz", allow_pickle=False) as a:
            np.testing.assert_array_equal(a["train"], tr)
            np.testing.assert_array_equal(a["centers"], part.centers)
            y = a["labels"][tr]
        x = inputs(library.ectopic[tr], library.sinus[tr])
        if method == "pvc":
            x[:, 8:] = 0
        del library
    train(x, y.ravel(), 100 + part.number, TRAINING[method], method != "pvc", path)


def train_controls(runs: Path, parts: list[Fold], jobs: int) -> None:
    """以每轮的断点续训五种对照，正式权重不交给训练函数。"""
    root = audit_root(runs)
    todo = [
        (part, k)
        for k in TRAINING
        if k != "x2"
        for part in parts
        if not weight_path(root, part, k).exists()
    ]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        work = [pool.submit(fit_one, runs, part, k) for part, k in todo]
        for n, task in enumerate(as_completed(work), 1):
            task.result()
            print(f"对照训练完成 {n}/{len(work)}。", flush=True)


def side(site: np.ndarray) -> np.ndarray:
    """左侧包括六个左流出道部位和其余左室。"""
    return (site < 6) | (site == 13)


def fraction(beats: np.ndarray) -> np.ndarray:
    """从八个独立导联的第四路提取早搏 V2 的 R 波占比。"""
    v2 = beats[:, 3]
    return v2.max(axis=1) / np.maximum(np.ptp(v2, axis=1), 1e-6)


def unit(signals: np.ndarray) -> np.ndarray:
    """八导联合并中心化，归一后的内积等于 Pearson 相关。"""
    flat = signals.reshape(-1, 320).astype(np.float32)
    flat -= flat.mean(axis=1, keepdims=True)
    return flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)


def closest(query: np.ndarray, bank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逐批穷举本折训练心跳，内存中只保留一批相关和最像一次的编号。"""
    x = unit(query)
    values = np.empty(len(x), np.float32)
    indices = np.empty(len(x), np.int32)
    for start in range(0, len(x), 128):
        sl = slice(start, start + 128)
        corr = x[sl] @ bank.T
        best = corr.argmax(axis=1)
        indices[sl] = best
        values[sl] = corr[np.arange(len(best)), best]
    return values, indices


def wave_batch(root: Path, name: str, part: Fold) -> dict[str, np.ndarray]:
    """按存档顺序收集考试波形，命名世界只替换同一批起点的真值。"""
    base = collect(root / "base", part.exam)
    if name in ANGLES:
        with np.load(root / name / "labels.npz", allow_pickle=False) as z:
            sl = slice(100 * part.number, 100 * (part.number + 1))
            np.testing.assert_array_equal(z["source"][sl], base["source"])
            base["site"] = z["site"][sl]
    elif name != "base":
        base.update(collect(root / name, part.exam))
    return base


def test_inputs(root: Path, name: str, part: Fold, pilot: Pilot) -> np.ndarray:
    """模拟沿用该折考试噪声，试验组直接用分拍后的波形。"""
    if name == "pilot":
        return pilot_inputs(pilot, True)
    batch = wave_batch(root, name, part)
    return exam_inputs(inputs(batch["ectopic"], batch["sinus"]), part.number, True)


def test_fold(data: Path, runs: Path, part: Fold) -> None:
    """分别保存各折单模型预测、左右对照和最近邻，无需留下高维网络激活。"""
    import torch

    torch.set_num_threads(1)
    root = audit_root(runs)
    pilot = read_pilot(data, runs)
    todo = [
        n
        for n in (*WORLDS, "pilot")
        if n not in ANGLES and not (root / n / f"fold-{part.number}.npz").exists()
    ]
    if not todo:
        return
    library = load_library(current_library(runs)[0])
    tr = part.training
    original = {
        "ectopic": library.ectopic[tr],
        "sinus": library.sinus[tr],
        "site": library.site[tr],
    }
    del library
    results = {name: {} for name in todo}
    start = monotonic()
    for name in todo:
        x = test_inputs(root, name, part, pilot)
        for k in TRAINING:
            a = x
            if k == "pvc":
                a = x.copy()
                a[:, 8:] = 0
            results[name][k] = predict(weight_path(root, part, k), a)
    # 一种身体的输入库不同。它的 V2 对照和最近邻也只从自己的训练数据中产生。
    for suffix in ("", "_body"):
        train = original if not suffix else collect(root / "one_body", tr)
        bank = unit(train["ectopic"])
        normal = unit(train["sinus"])
        truth = train["site"].ravel()
        raw = fraction(train["ectopic"].reshape(-1, 8, 40))
        lr = LogisticRegression(alpha=0.001, max_iter=1000).fit(
            raw[:, None], side(truth)
        )
        for name in todo:
            x = test_inputs(root, name, part, pilot)
            result = results[name]
            result["v2" + suffix] = lr.predict_proba(fraction(x)[:, None])[:, 1]
            best, idx = closest(x[:, :8], bank)
            result["near" + suffix] = best
            result["match" + suffix] = truth[idx]
            # 正常心跳每人一条，取第一次配对时的测量噪声。
            y = x if name == "pilot" else x[::40]
            result["sinus" + suffix] = closest(y[:, 8:], normal)[0]
            if suffix:
                save(root / name / f"fold-{part.number}.npz", **result)
            if monotonic() - start >= 48:
                print(
                    f"第 {part.number} 折已检索至 {name}，训练库为{'单一身体' if suffix else '多种身体'}。",
                    flush=True,
                )
                start = monotonic()
        del bank
    print(f"第 {part.number} 折全部世界已打分。", flush=True)


# 第零行永远是原样本，下面每一行都代表一次完整的按人重抽。
DRAWS = 2000
COARSE = {
    "wall_septum": ((11, 6), (7, 8, 9, 10)),
    "left_right_cusp": ((7, 9), (8, 10)),
    "above_below": ((6, 7, 8), (9, 10, 11)),
}


def weights(n: int, draws: int = DRAWS) -> np.ndarray:
    """生成每个人在原样本和各轮重抽中出现的次数，跨训练和世界复用相同种子。"""
    ids = np.random.default_rng(0).integers(0, n, (draws, n))
    counts = np.ones((draws + 1, n))
    counts[1:] = np.bincount(
        (ids + np.arange(draws)[:, None] * n).ravel(), minlength=draws * n
    ).reshape(draws, n)
    return counts


def interval(values: np.ndarray) -> dict:
    """保留点估计和成对重抽的百分位区间，另报有效重抽次数。"""
    valid = values[1:][np.isfinite(values[1:])]
    if not np.isfinite(values[0]) or not len(valid):
        raise ValueError("指标没有可用的点估计或区间")
    return {
        "estimate": float(values[0]),
        "ci95": np.quantile(valid, [0.025, 0.975]).tolist(),
        "valid": len(valid),
    }


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """重抽中没有对应病人时将该指标记为缺失，不把分母为零当成答错。"""
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


@dataclass(frozen=True)
class Sample:
    """把逐拍统计量先合到病人，再用同一组计数进行全部重抽。"""

    counts: np.ndarray
    person: np.ndarray

    def subset(self, mask: np.ndarray) -> "Sample":
        """筛选心跳时保留原有病人编号和重抽权重。"""
        return Sample(self.counts, self.person[mask])

    def means(self, items: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """把多项指标一起累加，保留每位病人的有效心跳数。"""
        columns = np.column_stack([np.ones(len(self.person)), *items.values()])
        by_person = np.zeros((self.counts.shape[1], columns.shape[1]))
        np.add.at(by_person, self.person, columns)
        total = self.counts @ by_person
        return dict(zip(items, ratio(total[:, 1:], total[:, :1]).T, strict=True))

    def mean(self, v: np.ndarray) -> np.ndarray:
        """按当次抽到的总心跳数求均值。"""
        return self.means({"value": v})["value"]

    def auc(self, y: np.ndarray, score: np.ndarray) -> np.ndarray:
        """先数每对病人的正负胜场，再按两人重复次数之积求 AUC，并列计半分。"""
        pos = self.person[y]
        neg = self.person[~y]
        n = self.counts.shape[1]
        a, b = score[y], score[~y]
        order = np.argsort(b)
        # 前缀计数让每个阳性分数只需查两次表，不构造逐拍两两比较的矩阵。
        prefix = np.zeros((len(b) + 1, n), np.int32)
        prefix[np.arange(1, len(b) + 1), neg[order]] = 1
        np.cumsum(prefix, axis=0, out=prefix)
        lo = np.searchsorted(b[order], a, side="left")
        hi = np.searchsorted(b[order], a, side="right")
        pair = np.zeros((n, n))
        np.add.at(pair, pos, prefix[lo] + prefix[hi])
        wins = np.sum((self.counts @ pair) * self.counts, axis=1) * 0.5
        totals = (self.counts @ np.bincount(pos, minlength=n)) * (
            self.counts @ np.bincount(neg, minlength=n)
        )
        return ratio(wins, totals)


def categorical(
    sample: Sample, prob: np.ndarray, labels: np.ndarray, left: np.ndarray
) -> dict[str, np.ndarray]:
    """左右和部位共用八成最短前缀规则，自信错以各真实侧的全部病例为分母。"""
    order = np.argsort(-prob, axis=1, kind="stable")
    ranked = np.take_along_axis(prob, order, axis=1)
    k = (np.cumsum(ranked, axis=1) < 0.8).sum(1) + 1
    rank = (order == labels[:, None]).argmax(1)
    sure = ranked[:, 0] >= 0.8
    bad = sure & (rank != 0)
    stats = sample.means(
        {
            "top": rank == 0,
            "claim": ranked[:, 0],
            "cover": rank < k,
            "size": k,
            "loss": -np.log(np.clip(prob[np.arange(len(labels)), labels], 1e-15, 1)),
            "confident": sure,
        }
    )
    for key, m in (("wrong_left", left), ("wrong_right", ~left)):
        stats[key] = sample.subset(m).mean(bad[m])
    if prob.shape[1] == 2:
        stats.update(
            sample.subset(sure).means(
                {"confident_top": rank[sure] == 0, "confident_claim": ranked[sure, 0]}
            )
        )
        stats["auc"] = sample.auc(left, prob[:, 1])
    return stats


def side_metrics(
    sample: Sample, prob: np.ndarray, left: np.ndarray
) -> dict[str, np.ndarray]:
    """两类按右、左排列，左侧概率与原五折单模型口径一致。"""
    return categorical(
        sample, np.column_stack((1 - prob, prob)), left.astype(int), left
    )


def standardized(
    sample: Sample, site: np.ndarray, target: np.ndarray, items: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """每次重抽先在各部位内平均，再使用事先固定的试验组部位比例。"""
    total = {k: np.zeros(len(sample.counts)) for k in items}
    for s in np.flatnonzero(target):
        mask = site == s
        part = sample.subset(mask).means({k: v[mask] for k, v in items.items()})
        for k in items:
            total[k] += target[s] * part[k]
    return total


def model_metrics(
    sample: Sample,
    prob: np.ndarray,
    site: np.ndarray,
    left: np.ndarray,
    target: np.ndarray,
) -> dict[str, np.ndarray]:
    """保留原考试部位比例的主结果和按试验组比例计算的痕迹对照。"""
    result = {
        "side_" + k: v for k, v in side_metrics(sample, left_score(prob), left).items()
    }
    keep = np.isin(site, DETAILED)
    d = detailed(prob[keep])
    y = np.searchsorted(DETAILED, site[keep])
    small = sample.subset(keep)
    site_stats = categorical(small, d, y, left[keep])
    result.update({"site_" + k: v for k, v in site_stats.items()})
    all_prob = prob @ SITE_MATRIX
    for name, (a, b) in COARSE.items():
        mask = np.isin(site, a + b)
        score = all_prob[mask][:, a].sum(1) / np.maximum(
            all_prob[mask][:, a + b].sum(1), 1e-15
        )
        result[name] = sample.subset(mask).auc(np.isin(site[mask], a), score)
    if len(site) > sample.counts.shape[1]:
        # 模拟病人每人有多个部位。真人部位构成本身已符合目标，不做重复加权。
        order = np.argsort(-d, axis=1, kind="stable")
        size = (np.cumsum(np.take_along_axis(d, order, 1), axis=1) < 0.8).sum(1) + 1
        rank = (order == y[:, None]).argmax(1)
        matched = standardized(
            small,
            site[keep],
            target,
            {
                "cover": rank < size,
                "top": rank == 0,
                "size": size,
                "loss": -np.log(d[np.arange(len(y)), y].clip(1e-15)),
            },
        )
    else:
        matched = {k: site_stats[k] for k in ("cover", "top", "size", "loss")}
    result.update({"matched_" + k: v for k, v in matched.items()})
    return result


def medians(values: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """逐列求带权中位数，恰好平分时取相邻两个有权样本的均值。"""
    a = values.reshape(len(values), -1)
    order = np.argsort(a, axis=0, kind="stable")
    out = np.empty((len(mass), a.shape[1]))
    boundary = mass.sum(axis=1) * 0.5
    # 先按原样本分布确定一个较窄的查找区间。重抽中落在区间外的列再完整搜索。
    for start in range(0, a.shape[1], 32):
        ranks = order[:, start : start + 32]
        cumulative = mass[0][ranks].cumsum(axis=0)
        before = np.zeros_like(ranks, dtype=float)
        bounds = []
        for j, idx in enumerate(ranks.T):
            low, high = np.searchsorted(
                cumulative[:, j], boundary[0] * np.array([0.87, 1.13])
            )
            before[idx[:low], j] = 1
            bounds.append((low, min(high + 1, len(idx))))
        initial = mass @ before
        for j, (low, high) in enumerate(bounds):
            idx = ranks[:, j]
            ordered = a[idx, start + j]
            cdf = mass[:, idx[low:high]].cumsum(axis=1) + initial[:, j, None]
            # 浮点加法的次序可能不同，使用相对于总权重的舍入容差识别平分。
            tol = boundary[:, None] * 1e-12
            first = (cdf < boundary[:, None] - tol).sum(axis=1) + low
            last = (cdf <= boundary[:, None] + tol).sum(axis=1) + low
            rare = np.flatnonzero((first == low) | (last >= high))
            if len(rare):
                full = mass[np.ix_(rare, idx)].cumsum(axis=1)
                first[rare] = (full < boundary[rare, None] - tol[rare]).sum(axis=1)
                last[rare] = (full <= boundary[rare, None] + tol[rare]).sum(axis=1)
            out[:, start + j] = (ordered[first].astype(float) + ordered[last]) / 2
    return out.reshape((len(mass), *values.shape[1:]))


def mass_by_site(sample: Sample, site: np.ndarray, target: np.ndarray) -> np.ndarray:
    """保持目标部位构成不变，同一部位内各心跳按抽中病人的次数分配。"""
    mass = sample.counts[:, sample.person].copy()
    for s in np.unique(site):
        mask = site == s
        mass[:, mask] *= target[s] / mass[:, mask].sum(1, keepdims=True)
    return mass


def correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """对每次重抽的两组中位波形拼接八导联后算相关。"""
    x, y = (v.reshape(len(v), -1) for v in (a, b))
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    return ratio(
        np.sum(x * y, axis=1), np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    )


def clinical_medians(
    pilot: Pilot, sample: Sample
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """按第 13.1 节用所有可信记录量宽度，用有明确部位的早搏比较中位波形。"""
    wave = {}
    stats = {}
    for key, mask in (
        ("right", ~pilot.left),
        ("left", pilot.left),
        ("sinus", pilot.has_sinus),
    ):
        beats = pilot.sinus if key == "sinus" else pilot.ectopic
        width = np.array([duration(x) for x in beats[mask]])
        stats["width_" + key] = medians(width, sample.counts[:, mask])
        selected = mask if key == "sinus" else mask & np.isin(pilot.site, DETAILED)
        wave[key] = medians(beats[selected], sample.counts[:, selected])
    return wave, stats


def morphology(
    sample: Sample,
    site: np.ndarray,
    ectopic: np.ndarray,
    sinus: np.ndarray,
    target: np.ndarray,
    reference: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """模拟用未加测量噪声的输入，左右分别固定部位比例，正常心跳每人只计一次。"""
    stats = {}
    for key, labels in (
        ("left", DETAILED[:5]),
        ("right", DETAILED[5:]),
        ("sinus", None),
    ):
        if labels is None:
            beats = sinus
            mass = sample.counts
        else:
            mask = np.isin(site, labels)
            beats = ectopic[mask]
            mass = mass_by_site(sample.subset(mask), site[mask], target)
        stats["width_" + key] = medians(np.array([duration(x) for x in beats]), mass)
        stats["corr_" + key] = correlation(medians(beats, mass), reference[key])
    return stats


def neighbors(
    sample: Sample, pred: dict[str, np.ndarray], site: np.ndarray, target: np.ndarray
) -> dict[str, np.ndarray]:
    """在细分部位和全部早搏上分别统计检索相关，正常心跳单独计算。"""
    keep = np.isin(site, DETAILED)
    detail = sample.subset(keep)
    items = {}
    for suffix in ("", "_body"):
        near = pred["near" + suffix]
        hit = pred["match" + suffix][keep] == site[keep]
        items["nearest_pvc" + suffix] = medians(
            near[keep], sample.counts[:, detail.person]
        )
        items["nearest_all" + suffix] = medians(near, sample.counts[:, sample.person])
        items["nearest_sinus" + suffix] = medians(pred["sinus" + suffix], sample.counts)
        items["agreement" + suffix] = detail.mean(hit)
        if len(site) > sample.counts.shape[1]:
            items["matched_agreement" + suffix] = standardized(
                detail, site[keep], target, {"hit": hit}
            )["hit"]
        else:
            items["matched_agreement" + suffix] = items["agreement" + suffix]
    return items


def signature(
    sample: Sample,
    site: np.ndarray,
    x: np.ndarray,
    prob: np.ndarray,
    target: np.ndarray,
) -> dict[str, np.ndarray]:
    """统计真实右侧六部位的净面积和全十五个部位的原始概率，保留每个分量。"""
    keep = np.isin(site, DETAILED[5:])
    area = qrs_area(x[keep]) / 24
    guesses = prob[keep] @ SITE_MATRIX
    values = {f"area_{j}": v for j, v in enumerate(area.T)}
    values.update({f"prob_{j}": v for j, v in enumerate(guesses.T)})
    values["positive_I"] = area[:, 0] > 0
    values["v2_right"] = fraction(x[keep])
    small = sample.subset(keep)
    if len(site) == sample.counts.shape[1]:
        return small.means(values)
    right = target.copy()
    right[:6] = 0
    return standardized(small, site[keep], right / right.sum(), values)


def matched_v2(
    sample: Sample, site: np.ndarray, x: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """用完整部位比例计算左右 V2 区分度，按分数排序并给并列各半分。"""
    keep = np.isin(site, DETAILED)
    s = site[keep]
    small = sample.subset(keep)
    v = fraction(x[keep])
    order = np.argsort(v, kind="stable")
    a = order[s[order] < 6]
    b = order[s[order] >= 6]
    lo = np.searchsorted(v[b], v[a])
    hi = np.searchsorted(v[b], v[a], side="right")
    results = []
    for start in range(0, len(small.counts), 64):
        portion = Sample(small.counts[start : start + 64], small.person)
        mass = mass_by_site(portion, s, target)
        negative = np.pad(np.cumsum(mass[:, b], axis=1), ((0, 0), (1, 0)))
        below = (negative[:, lo] + negative[:, hi]) / 2
        results.append(
            np.sum(below * mass[:, a], axis=1) / (mass[:, a].sum(1) * negative[:, -1])
        )
    return np.concatenate(results)


def trace_difference(current: dict, base: dict, real: dict) -> dict[str, np.ndarray]:
    """把当前世界和真人分别减去零改动，计算变化方向、长度比和前窦偏移。"""
    delta = {}
    for name, n in (("area", 8), ("prob", 15)):
        keys = [f"{name}_{i}" for i in range(n)]
        diff = np.column_stack([current[k] - base[k] for k in keys])
        ref = np.column_stack([real[k] - base[k] for k in keys])
        a = np.linalg.norm(diff, axis=1)
        b = np.linalg.norm(ref, axis=1)
        delta[name + "_cosine"] = ratio(np.sum(diff * ref, axis=1), a * b)
        delta[name + "_ratio"] = ratio(a, b)
        for j, key in enumerate(keys):
            delta["delta_" + key] = diff[:, j]
    return delta


def score_sample(
    sample: Sample,
    site: np.ndarray,
    left: np.ndarray,
    x: np.ndarray,
    pred: dict[str, np.ndarray],
    target: np.ndarray,
) -> dict[str, np.ndarray]:
    """把同一折的左右、部位、痕迹与两种训练库的检索成绩存成扁平数值列。"""
    values = {}
    for method in TRAINING:
        metrics = model_metrics(sample, pred[method], site, left, target)
        values.update({f"{method}.{k}": v for k, v in metrics.items()})
    for name in ("v2", "v2_body"):
        stats = side_metrics(sample, pred[name], left)
        values.update({f"{name}.side_{k}": v for k, v in stats.items()})
    values.update(neighbors(sample, pred, site, target))
    values.update(signature(sample, site, x, pred["x2"], target))
    return values


def pilot_scores(
    root: Path, parts: list[Fold], pilot: Pilot, sample: Sample, target: np.ndarray
) -> dict[str, np.ndarray]:
    """同一批真人由各折分别评分，再逐项平均。固定四个最常见标签计算描述性对照。"""
    scores = []
    for part in parts:
        with np.load(
            root / "pilot" / f"fold-{part.number}.npz", allow_pickle=False
        ) as z:
            scores.append(
                score_sample(
                    sample, pilot.site, pilot.left, pilot.ectopic, dict(z), target
                )
            )
    values = {k: np.mean([s[k] for s in scores], axis=0) for k in scores[0]}
    common = np.argsort(-target, kind="stable")[:4]
    keep = np.isin(pilot.site, DETAILED)
    values["common_four"] = sample.subset(keep).mean(np.isin(pilot.site[keep], common))
    values["uniform"] = np.full(len(sample.counts), np.log(11))
    values["raw_v2_auc"] = sample.auc(pilot.left, fraction(pilot.ectopic))
    return values


def world_scores(runs: Path, data: Path, parts: list[Fold], name: str) -> None:
    """按世界保存点估计和逐次重抽的统计量，后续可直接作成对差，避免重复检索。"""
    root = audit_root(runs)
    dest = root / name / "statistics.npz"
    if dest.exists():
        return
    pilot = read_pilot(data, runs)
    target = (
        np.bincount(pilot.site[np.isin(pilot.site, DETAILED)], minlength=15)
        / np.isin(pilot.site, DETAILED).sum()
    )
    real = Sample(weights(len(pilot.ids)), np.arange(len(pilot.ids)))
    ref, widths = clinical_medians(pilot, real)
    if name == "pilot":
        values = pilot_scores(root, parts, pilot, real, target)
        values.update(widths)
    else:
        q = "base" if name in ANGLES else name
        batches = [wave_batch(root, name, f) for f in parts]
        site = np.concatenate([v["site"] for v in batches]).ravel()
        ectopic = np.concatenate([v["ectopic"] for v in batches]).reshape(-1, 8, 40)
        sinus = np.concatenate([v["sinus"] for v in batches])
        sample = Sample(weights(len(sinus)), np.repeat(np.arange(len(sinus)), 40))
        preds = []
        for f in parts:
            with np.load(root / q / f"fold-{f.number}.npz", allow_pickle=False) as z:
                preds.append(dict(z))
        joined = {k: np.concatenate([p[k] for p in preds]) for k in preds[0]}
        values = score_sample(sample, site, side(site), ectopic, joined, target)
        print(f"{name} 已完成预测和检索区间，正在复算宽度和波形相关。", flush=True)
        values.update(morphology(sample, site, ectopic, sinus, target, ref))
        values["raw_v2_auc"] = matched_v2(sample, site, ectopic, target)
    save(dest, **values)
    print(f"{name} 已保存全部按人重抽的结果。", flush=True)


def summarize(root: Path) -> dict:
    """由同一批病人的重抽结果作各世界与零改动、各训练办法之间的配对差。"""
    scores = {}
    for name in (*WORLDS, "pilot"):
        with np.load(root / name / "statistics.npz", allow_pickle=False) as z:
            scores[name] = dict(z)
    base, real = scores["base"], scores["pilot"]
    output = {}
    for name, row in scores.items():
        change = {}
        contrasts = {}
        for method in TRAINING:
            if name != "pilot":
                paired = {
                    k: interval(base[k] - v)
                    for k, v in row.items()
                    if k.startswith(method + ".")
                }
                change[method] = {k.split(".")[1]: v for k, v in paired.items()}
            if method != "x2":
                pairs = {}
                for k, v in row.items():
                    group, _, metric = k.partition(".")
                    if group != method:
                        continue
                    other = "x2." + metric
                    pairs[metric] = interval(row[other] - v)
                    if name != "pilot" and metric in (
                        "site_cover",
                        "site_loss",
                        "site_size",
                    ):
                        pairs["drop_" + metric] = interval(
                            (base[other] - row[other]) - (base[k] - v)
                        )
                contrasts["x2_minus_" + method] = pairs
            rival = "v2_body" if method == "body" else "v2"
            contrasts[method + "_minus_v2"] = {
                k.partition(".")[2]: interval(
                    v - row[rival + "." + k.partition(".")[2]]
                )
                for k, v in row.items()
                if k.startswith(method + ".side_")
            }
        trace = {}
        if name != "base":
            delta = trace_difference(row, base, real)
            trace = {k: interval(v) for k, v in delta.items()}
        possible = (
            name not in ("pilot", "base")
            and trace["area_cosine"]["estimate"] >= 0.7
            and trace["area_ratio"]["estimate"] >= 0.5
            and trace["delta_prob_6"]["estimate"] > 0
        )
        output[name] = {
            "scores": {k: interval(v) for k, v in row.items()},
            "base_minus_world": change,
            "comparisons": contrasts,
            "trace": trace,
            "possible": possible,
        }
    return output


def cell(item: dict) -> str:
    """给表内每个估计同时标上按人重抽的 95% 区间。"""
    lo, hi = item["ci95"]
    return f"{item['estimate']:.4f} [{lo:.4f}, {hi:.4f}]"


def tables(output: dict) -> str:
    """检查日志保留主结果，全量表可由报告直接链接。"""
    lines = [
        "# 错的世界逐项结果",
        "",
        "各格为估计值和按病人配对重抽 2000 次的 95% 区间。比例以 0 到 1 表示，损失用自然对数。x0 至 x3 为误差倍数，pvc 为只看早搏，body 为单一身体。pilot 为试验组。",
        "",
        "## 主要比较",
        "",
        "覆盖下降取零改动减该世界。最后一列是两个下降量之差，负值表示 2 倍掉得更少。",
        "",
        "| 世界 | 2 倍覆盖 | 下降 | 损失 | 大小 | 0 倍覆盖 | 下降 | 损失 | 大小 | 下降差 |",
        "|---|" + "---:|" * 9,
    ]
    for name, r in output.items():
        if name == "pilot":
            continue
        columns = []
        for m in ("x2", "x0"):
            columns.extend(
                [
                    r["scores"][m + ".site_cover"],
                    r["base_minus_world"][m]["site_cover"],
                    r["scores"][m + ".site_loss"],
                    r["scores"][m + ".site_size"],
                ]
            )
        columns.append(r["comparisons"]["x2_minus_x0"]["drop_site_cover"])
        lines.append(f"| {name} | " + " | ".join(map(cell, columns)) + " |")
    lines += [
        "",
        "## 左右",
        "",
        "每个格子先列模型，再列只看 V2 的结果。两者分别使用同一折和同一种训练库。自信指把握至少八成。",
        "",
        "| 世界 | 训练 | AUC | 第一名答对 | 把握 | 覆盖 | 大小 | 损失 | 真左自信错 | 真右自信错 | 自信比例 | 自信时答对 | 自信时把握 |",
        "|---|---|" + "---:|" * 11,
    ]
    for name, r in output.items():
        s = r["scores"]
        for method in TRAINING:
            rival = "v2_body" if method == "body" else "v2"
            columns = [
                cell(s[method + ".side_" + k]) + "<br>" + cell(s[rival + ".side_" + k])
                for k in (
                    "auc",
                    "top",
                    "claim",
                    "cover",
                    "size",
                    "loss",
                    "wrong_left",
                    "wrong_right",
                    "confident",
                    "confident_top",
                    "confident_claim",
                )
            ]
            lines.append(f"| {name} | {method} | " + " | ".join(columns) + " |")
    lines += [
        "",
        "## 十一个部位与三组右侧粗对比",
        "",
        "右侧三项为组内 AUC。自信错以各真实侧有明确部位的心跳为分母。",
        "",
        "| 世界 | 训练 | 第一名答对 | 把握 | 覆盖 | 大小 | 损失 | 真左自信错 | 真右自信错 | 壁与间隔 | 左右窦和间隔 | 瓣上与瓣下 | 常见四个覆盖 | 均匀损失 |",
        "|---|---|" + "---:|" * 12,
    ]
    for name, r in output.items():
        s = r["scores"]
        for method in TRAINING:
            columns = [
                cell(s[method + "." + k])
                for k in (
                    "site_top",
                    "site_claim",
                    "site_cover",
                    "site_size",
                    "site_loss",
                    "site_wrong_left",
                    "site_wrong_right",
                    *COARSE,
                )
            ]
            columns.extend(
                [
                    cell(s[k]) if name == "pilot" else "—"
                    for k in ("common_four", "uniform")
                ]
            )
            lines.append(f"| {name} | {method} | " + " | ".join(columns) + " |")
    lines += [
        "",
        "## 痕迹和相似性",
        "",
        "采用 2 倍模型，覆盖按真人部位构成加权。波形相关与宽度按右、左、正常排列。最近邻相关为逐人检索结果的中位数，早搏限细分部位。",
        "",
        "| 世界 | 覆盖 | 大小 | 损失 | I 向上 | V2 原始 AUC | 前窦概率 | 余弦 | 幅度比 | 前窦变化 | 宽度（ms） | 波形相关 | 早搏最像 | 同部位 | 正常最像 |",
        "|---|" + "---:|" * 14,
    ]
    for name, r in output.items():
        s = r["scores"]
        columns = [
            cell(s[k])
            for k in (
                "x2.matched_cover",
                "x2.matched_size",
                "x2.matched_loss",
                "positive_I",
                "raw_v2_auc",
                "prob_6",
            )
        ]
        columns.extend(
            [
                cell(r["trace"][k]) if name != "base" else "—"
                for k in ("area_cosine", "area_ratio", "delta_prob_6")
            ]
        )
        columns.extend(
            [
                "<br>".join(cell(s[k + "_" + t]) for t in ("right", "left", "sinus"))
                if k + "_left" in s
                else "—"
                for k in ("width", "corr")
            ]
        )
        columns.extend(
            [cell(s[k]) for k in ("nearest_pvc", "matched_agreement", "nearest_sinus")]
        )
        lines.append(f"| {name} | " + " | ".join(columns) + " |")
    return "\n".join(lines) + "\n"


def audit(data: Path, runs: Path, jobs: int, timing: dict[str, float]) -> None:
    """第九节第一批的唯一入口。零改动通过后才允许生成、训练和比较。"""
    started = perf_counter()
    parts = folds(runs)
    root = audit_root(runs)
    cases = verify_zero(data, runs, parts, jobs)
    timing["zero"] = perf_counter() - started
    start = perf_counter()
    naming(data, runs, collect(root / "base", [c.index for c in cases]))
    make_waves(data, runs, cases, jobs)
    timing["generate"] = perf_counter() - start
    start = perf_counter()
    train_controls(runs, parts, jobs)
    timing["train"] = perf_counter() - start
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for task in as_completed(
            [pool.submit(test_fold, data, runs, f) for f in parts]
        ):
            task.result()
        tasks = [
            pool.submit(world_scores, runs, data, parts, name)
            for name in (*WORLDS, "pilot")
            if not (root / name / "statistics.npz").is_file()
        ]
        for task in as_completed(tasks):
            task.result()
    timing["predict_and_score"] = perf_counter() - start
    output = summarize(root)
    results = runs / "check"
    write_json(
        results / "audit.json",
        {
            "physics_version": PHYSICS_VERSION,
            "zero": json.loads((root / "zero.json").read_text()),
            "draws": DRAWS,
            "training": TRAINING,
            "worlds": output,
        },
    )
    rows = tables(output)
    (results / "audit-tables.md").write_text(rows)
    print(rows.split("## 左右")[0], flush=True)
    print(
        f"已按人给出六种训练、十八个世界和试验组的区间。完整表见 {results / 'audit-tables.md'}。"
    )
