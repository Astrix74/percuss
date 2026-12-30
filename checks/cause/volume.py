"""加入肺和心室血液后，右侧分散是否减小？checks cause --part torso 先核对边界元与两种网格，再把配对差写入 docs/research/cause.json。"""

from pathlib import Path

import numpy as np

from checks.cause.cases import RIGHT, Case, Paths
from checks.cause.paired import collect, draws, resampled, sample_waves, summary
from checks.cause.stats import Cohort, correlation, interval, wave_checks, widths
from percuss.physics.activation import Activation
from percuss.run import save

FINE_CASES = (0, 27, 54)


def boundary(paths: Paths, number: int, sites: np.ndarray) -> np.ndarray:
    """有快速层试验时沿用 A 的边界元波形，单独运行躯干试验时只算定稿。"""
    original = paths.root / f"regions/people-{number}.npz"
    dest = paths.root / f"torso/boundary-{number}.npz"
    if not original.exists() and not dest.exists():
        case = Case.draw(paths, number)
        field = case.weights(
            paths.grid(case.torso, number // 3), case.pose, case.electrodes
        )
        wave, _ = case.waves(field, *case.times(Activation(case.heart, case.tissue)))
        save(dest, wave=wave, site=case.sites)
    path = original if original.exists() else dest
    with np.load(path) as data:
        if not np.array_equal(data["site"], sites):
            raise ValueError("两种求解方法的起点不一致。")
        return data["wave"][0] if path == original else data["wave"]


def refinement(folder: Path) -> dict:
    """取相同三人，比较肺和血液引起的波形变化。长度比以细网格为分母。"""
    checks = []
    for number in FINE_CASES:
        changes = []
        for step in (4, 2):
            with np.load(folder / f"{step}mm-{number}.npz") as data:
                changes.append(np.diff(data["wave"], axis=0).ravel())
        coarse, fine = changes
        checks.append(
            (correlation(coarse, fine), np.linalg.norm(coarse) / np.linalg.norm(fine))
        )
    lower, upper = np.min(checks, 0), np.max(checks, 0)
    return {
        "people": len(checks),
        "correlation": [float(lower[0]), float(upper[0])],
        "length_ratio": [float(lower[1]), float(upper[1])],
        "valid": bool(lower[0] >= 0.90 and lower[1] >= 0.80 and upper[1] <= 1.25),
    }


def analyze(paths: Paths, cohort: Cohort) -> dict:
    """两组同时换用体积法，按人配对重抽一千次。正差表示加肺和血液后方差变大。"""
    folder = paths.root / "torso"
    data = collect(folder, "4mm-", numeric=True)
    wave, sites, sinus = (
        data["wave"].astype(float),
        data["site"],
        data["sinus"].astype(float),
    )
    reference = np.stack(
        [boundary(paths, i, labels) for i, labels in enumerate(sites)]
    ).astype(float)
    median = float(
        np.median(
            [
                correlation(a, b)
                for a, b in zip(
                    reference.reshape(-1, 320), wave[:, 0].reshape(-1, 320), strict=True
                )
            ]
        )
    )
    right = cohort.side(RIGHT)
    baseline = summary(sample_waves(reference, sites, right), right)
    real = right.reference
    index = draws(len(wave), 1000)
    arms = {}
    samples = []
    for column, name in enumerate(("uniform", "mixed")):
        values = sample_waves(wave[:, column], sites, right)
        row = summary(values, right)
        row["width_sd"] = float(widths(values.reshape(-1, 8, 40)).std())
        row["waves"] = wave_checks(
            cohort.pilot, wave[:, column], sites, sinus[:, column]
        )
        arms[name] = row
        samples.append(resampled(values, right.shares, index))
    uniform = arms["uniform"]
    difference = samples[1] - samples[0]
    return {
        "people": len(wave),
        "boundary": baseline,
        "boundary_correlation": median,
        "boundary_valid": bool(
            abs(uniform["total"] - 138) <= 5
            and abs(uniform["between"] - 27.5) <= 2
            and median >= 0.98
        ),
        "grid": refinement(folder),
        "real": real.summary(real),
        **arms,
        "paired_draws": len(index),
        "mixed_minus_uniform": {
            key: {
                "difference": arms["mixed"][key] - uniform[key],
                "ci95": interval(difference[:, i]),
            }
            for i, key in enumerate(("total", "between", "v2_v3"))
        },
    }
