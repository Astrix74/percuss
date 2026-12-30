"""哪种快速层规则能同时符合导管测量、阻滞与人群波形？checks cause --part regions 依次比较七组，汇总写到 docs/research/cause.json。"""

import json
from pathlib import Path

import numpy as np

from checks.cause.cases import LEFT, RIGHT, Paths
from checks.cause.paired import collect, draws, resampled, sample_waves, summary
from checks.cause.rules import RULES
from checks.cause.stats import (
    Cohort,
    Sample,
    correlation,
    interval,
    wave_checks,
    widths,
)
from percuss.sources import HEARTS


def timing(folder: Path) -> dict:
    """流出道高低两处只取间隔侧，另两处取原起搏试验的间隔中段与低段。每项都先减去同一颗心脏的心尖时长。"""
    measurements = []
    for number in range(1, 21):
        with np.load(folder / f"pace-{number}.npz") as data:
            measurements.append((data["pace"], data["split"], data["normal"]))
    pace, split, normal = (
        np.concatenate(group) for group in zip(*measurements, strict=True)
    )
    outflow = np.median(split[:, :, :4] - split[:, :, 4:5], axis=0)
    septum = np.median(pace[:, :, 2:4] - pace[:, :, 4:5], axis=0)
    result = {}
    for column, rule in enumerate(RULES):
        # 首轮五组的分侧复核引用了已取整的两项间隔时长，后两组直接读取未取整的起搏结果。
        middle = septum[column]
        tail = np.rint(middle) if rule.name in ("A", "B", "C", "C′", "D") else middle
        delta = np.r_[outflow[column, [0, 2]], tail]
        onset, span, crossing = np.median(pace[:, column, 6:], axis=0)
        result[rule.name] = {
            "width_differences": delta.tolist(),
            "septal_unrounded": middle.tolist(),
            "rmse": float(np.sqrt(np.mean((delta - [-5, -24, -16, -4]) ** 2))),
            "left_onset": float(onset),
            "left_span": float(span),
            "septal_crossing": float(crossing),
            "normal_right_span": float(np.median(normal[:, column, 1])),
        }
    return result


def morphology(folder: Path) -> dict:
    """按心脏统计束支阻滞和起搏方向，流出道的方向按每颗心脏二十四个起点换算。"""
    hearts = [
        json.loads((folder / f"shape-{name}.json").read_text()) for name in HEARTS
    ]
    return {
        rule.name: {
            key: float(np.mean([person[rule.name][key] for person in hearts]))
            / (24 if key in ("rv_down", "rv_up") else 1)
            for key in ("left", "right", "rv_down", "rv_up", "lcc", "apex")
        }
        for rule in RULES
    }


def lead_intervals(real: Sample, values: list[np.ndarray]) -> dict:
    """真人和模拟分别按人重抽。真人重抽后恢复原部位占比，缺失的部位不参与该次求和。"""
    rng = np.random.default_rng(1)
    lead = real.x[:, 0]
    index = rng.integers(0, len(lead), (1000, len(lead)))
    means = np.zeros((len(index), lead.shape[1]))
    for site, share in zip(real.sites, real.shares, strict=True):
        use = real.labels[index] == site
        means += (
            share
            * (use[:, :, None] * lead[index]).sum(1)
            / np.maximum(1, use.sum(1, keepdims=True))
        )
    halves = []
    for _ in range(500):
        order = rng.permutation(len(lead))
        halves.append(correlation(lead[order[::2]].mean(0), lead[order[1::2]].mean(0)))
    result = {}
    for rule, waves in zip(RULES, values, strict=True):
        individual = (
            np.einsum("s,nsbt->nt", real.shares, waves[:, :, :, 0]) / waves.shape[2]
        )
        selected = rng.integers(0, len(waves), (len(index), len(waves)))
        simulated = individual[selected].mean(1)
        result[rule.name] = interval(
            np.array([correlation(a, b) for a, b in zip(means, simulated, strict=True)])
        )
    return {
        "real_energy_fraction": float((lead**2).sum(1).mean() / 320),
        "real_split_median": float(np.median(halves)),
        "ci95": result,
    }


def width_sd(durations: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """按真人部位比例合并宽度的一、二阶矩。末三维为人、部位和拍，前面可有重抽次数。"""
    mean = durations.mean(axis=(-3, -1)) @ shares
    second = (durations**2).mean(axis=(-3, -1)) @ shares
    return np.sqrt(np.maximum(second - mean**2, 0))


def analyze(paths: Paths, cohort: Cohort) -> dict:
    """先报告起搏和形态，再比较试验组波形。分散和第一导联只作解释，不据此改规则。"""
    folder = paths.root / "regions"
    pacing = timing(folder)
    shape = morphology(folder)
    data = collect(folder, "people-")
    wave, sites, sinus = (
        data["wave"].astype(float),
        data["site"],
        data["sinus"].astype(float),
    )
    right, left = cohort.side(RIGHT), cohort.side(LEFT)
    right_waves = [sample_waves(wave[:, i], sites, right) for i in range(len(RULES))]
    results = {}
    durations = {}
    for i, rule in enumerate(RULES):
        values = right_waves[i]
        durations[rule.name] = widths(values.reshape(-1, 8, 40)).reshape(
            values.shape[:3]
        )
        results[rule.name] = {
            "rule": rule.description,
            "pacing": pacing[rule.name],
            "morphology": shape[rule.name],
            "waves": wave_checks(cohort.pilot, wave[:, i], sites, sinus[:, i]),
            "right": summary(values, right),
            "left": summary(sample_waves(wave[:, i], sites, left), left),
            "right_width_sd": float(width_sd(durations[rule.name], right.shares)),
            "right_width_sd_unweighted": float(durations[rule.name].std()),
        }
    index = draws(len(wave), 200)
    totals = {
        rule.name: resampled(values, right.shares, index)[:, 0]
        for rule, values in zip(RULES, right_waves, strict=True)
    }
    sd = {
        key: width_sd(values[index], right.shares) for key, values in durations.items()
    }
    return {
        "people": len(wave),
        "paced_hearts": 20,
        "shapes": len(HEARTS),
        "rules": results,
        "right_lead_i": lead_intervals(right, right_waves),
        "paired_draws": len(index),
        "d_minus_c_prime_total_ci95": interval(totals["D"] - totals["C′"]),
        "e_minus_b_total_ci95": interval(totals["E"] - totals["B"]),
        "e_minus_b_width_sd_ci95": interval(sd["E"] - sd["B"]),
    }
