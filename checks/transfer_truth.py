"""用可枚举的独立标量真值验证构成、分层区间和重复抽样的适用边界。"""

import math
import sys
from pathlib import Path

import numpy as np

from checks.transfer import losses, welch
from checks.transfer_lock import save

N = np.array([26, 5, 3, 14, 3, 20, 52, 18, 20, 24, 17])
REPS = 2000
SEED = 94107
SCENARIOS = (
    "composition_only",
    "side_only",
    "within_shift",
    "confidence_shift",
    "label_swap",
    "shared_cell",
    "rare_outlier",
    "selective_refusal",
    "missing_class",
)


def oracle(scenario: int, clinical: bool) -> tuple[np.ndarray, np.ndarray]:
    """指定质量、临床标签和完整概率，用标量循环计算期望损失的两种状态。"""
    rows, expected = [], []
    for high in [False, True]:
        for j in range(11):
            group = list(range(5)) if j < 5 else list(range(5, 11))
            k = len(group)
            a = 0.90 if high else 0.60
            b = (0.55 if high else 0.16) * (1 - 0.025 * j)
            winner = j
            if scenario == 2:
                b = 1 / k
            if clinical and scenario == 3:
                b *= 0.55
            if clinical and scenario == 5:
                winner = group[(group.index(j) + 1) % k]
            if clinical and scenario == 7 and not high:
                b = 1e-6
            row = [(1 - a) / (11 - k)] * 11
            for h in group:
                row[h] = a * b if h == winner else a * (1 - b) / (k - 1)
            if clinical and scenario == 4:
                squared = [p * p for p in row]
                row = [p / math.fsum(squared) for p in squared]
            side = math.fsum(row[i] for i in group)
            rows.append(row)
            expected.append(
                [-math.log(row[j]), -math.log(side), math.log(side) - math.log(row[j])]
            )
    return np.asarray(rows), np.asarray(expected).reshape(2, 11, 3)


def states(scenario: int, clinical: bool) -> np.ndarray:
    """对所有可能的观测状态核算一次，再用充分统计量进行重复模拟。"""
    rows, expected = oracle(scenario, clinical)
    actual = losses(np.tile(np.arange(11), 2), rows).reshape(expected.shape)
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)
    return actual


def linear(z: np.ndarray, clinical: bool) -> np.ndarray:
    """分别构造标准化同侧、主优势、原始差和左右差的分量。"""
    w = N / N.sum()
    sign = 1.0 if clinical else -1.0
    total = z[..., 0] * (w if clinical else 1 / 11)
    within = z[..., 2] * w
    return sign * np.stack([within, 2 * within - total, total, z[..., 1] * w], axis=-1)


def truth(scenario: int, pc: float) -> np.ndarray:
    """逐类直接求真值，独立于线性系数及正式评分器。"""
    _, c = oracle(scenario, True)
    _, s = oracle(scenario, False)
    cm = (1 - pc) * c[0] + pc * c[1]
    sm = 0.45 * s[0] + 0.55 * s[1]
    raw = np.average(cm[:, 0], weights=N) - sm[:, 0].mean()
    side, within = np.average(cm[:, 1:] - sm[:, 1:], axis=0, weights=N)
    comp = np.average(sm[:, 0], weights=N) - sm[:, 0].mean()
    return np.array([within, within - (side + comp), raw, side])


def summarize(
    point: np.ndarray, parts: np.ndarray, n: np.ndarray, target: float
) -> dict:
    """同时报告均值偏差、覆盖和方向误判的模拟标准误。"""
    _, _, lo, hi = welch(point, parts, n)
    bias = float(point.mean() - target)
    mcse = float(point.std(ddof=1) / math.sqrt(REPS))
    if np.ptp(point) < 1e-11:
        return {
            "truth": target,
            "bias": bias,
            "mcse_bias": mcse,
            "constant": True,
            "pass": bool(abs(bias) < 1e-11),
        }
    coverage = float(np.mean((lo <= target) & (hi >= target)))
    positive = float(np.mean(lo > 0))
    negative = float(np.mean(hi < 0))
    null = abs(target) <= 1e-11
    error = positive + negative if null else negative if target > 0 else positive
    return {
        "truth": target,
        "bias": bias,
        "mcse_bias": mcse,
        "coverage": coverage,
        "mcse_coverage": math.sqrt(coverage * (1 - coverage) / REPS),
        "false_direction_or_null_exclusion": error,
        "mcse_error": math.sqrt(error * (1 - error) / REPS),
        "positive": positive,
        "negative": negative,
        "mean_width": float(np.mean(hi - lo)),
        "pass": bool(
            abs(bias) <= max(0.005, 4 * mcse)
            and 0.92 <= coverage <= 0.98
            and (max(positive, negative) if null else error) <= 0.045
            and (not null or error <= 0.08)
        ),
    }


def scenario_result(scenario: int, rng: np.random.Generator) -> dict:
    """按患者和同一人体模型的实现抽样，另示伪独立的后果。"""
    c = linear(states(scenario, True), True)
    s = linear(states(scenario, False), False)
    pc = 0.99 if scenario == 7 else 0.55
    ps = 0.55 + 0.02 * (np.arange(20) % 5 - 2)
    fc = rng.binomial(N, pc, size=(REPS, 11)) / N
    size = 1 if scenario == 6 else 5
    fs = rng.binomial(size, ps, size=(REPS, 20)) / size
    dc, ds = c[1] - c[0], s[1] - s[0]
    point = (c[0] + s[0]).sum(0) + fc @ dc + fs.mean(1, keepdims=True) * ds.sum(0)
    targets = truth(scenario, pc)
    if scenario in (8, 9):
        mask = np.ones(11, dtype=bool)
        if scenario == 9:
            mask[4] = False
        accepted = fc @ N if scenario == 8 else np.full(REPS, N[mask].sum())
        total = c[1, :, 0] * (N.sum() / N)
        if scenario == 8:
            est = (fc @ (N * total)) / accepted
        else:
            est = (
                (c[0, mask, 0].sum() + fc[:, mask] @ dc[mask, 0])
                * N.sum()
                / N[mask].sum()
            )
        displacement = est - (c[0, :, 0].sum() + fc @ dc[:, 0])
        return {
            "declarations": 0,
            "primary": "ineligible",
            "mean_excluded_fraction": float(1 - accepted.mean() / N.sum()),
            "answered_minus_full_W": float(displacement.mean()),
            "mcse": float(displacement.std(ddof=1) / math.sqrt(REPS)),
        }
    results = {}
    for j, key in enumerate(("gap_W", "dominance", "raw_gap", "gap_S")):
        vc = fc * (1 - fc) * dc[:, j] ** 2 / (N - 1)
        vs = fs * (1 - fs) * (ds[:, j].sum() / 20) ** 2 / 4
        ns = np.r_[N, np.repeat(5, 20)]
        results[key] = summarize(
            point[:, j], np.column_stack([vc, vs]), ns, float(targets[j])
        )
        if scenario == 6 and key in ("gap_W", "dominance"):
            cell = fs.var(axis=1, ddof=1) * ds[:, j].sum() ** 2 / 20
            f = fs.mean(1, keepdims=True)
            naive = f * (1 - f) * ds[:, j] ** 2 / 199
            for title, v, n in [
                ("pooled_cell", cell, np.r_[N, 20]),
                ("false_iid_beats", naive, np.r_[N, np.repeat(200, 11)]),
            ]:
                results[key + "_" + title] = summarize(
                    point[:, j], np.column_stack([vc, v]), n, float(targets[j])
                )
    return results


def main(folder: Path) -> None:
    """只使用解析已知的合成分布，输出所有场景及失败记录。"""
    rng = np.random.default_rng(SEED)
    results = {key: scenario_result(i, rng) for i, key in enumerate(SCENARIOS, 1)}
    gate = all(
        results[k][metric]["pass"]
        for k in SCENARIOS[:5]
        for metric in ("gap_W", "dominance")
    )
    save(
        folder / "truth.json",
        {
            "regular_pass": gate,
            "seed": SEED,
            "studies_per_setting": REPS,
            "scenarios": results,
        },
    )
    print("Synthetic gate", gate)
    if not gate:
        raise SystemExit("合成验收未通过，停止真实评分。")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
