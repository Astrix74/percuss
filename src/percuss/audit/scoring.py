"""比较不同世界的定位成绩和波形偏差，按同一批病人计算配对差。"""

from pathlib import Path

import numpy as np

from percuss.anatomy.sites import DETAILED
from percuss.audit.controls import TRAINING
from percuss.audit.exam import wave_batch
from percuss.audit.worlds import ANGLES, WORLDS, audit_root
from percuss.data.pilot import Pilot, read_pilot
from percuss.infer.folds import Fold
from percuss.metrics.bootstrap import Sample, interval, medians, ratio, weights
from percuss.metrics.classification import (
    SITE_MATRIX,
    mass_by_site,
    model_metrics,
    side,
    side_metrics,
    standardized,
)
from percuss.run import save
from percuss.signal.prepare import duration, fraction, qrs_area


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
    """用所有可信记录量宽度，用有明确部位的早搏比较中位波形。"""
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
