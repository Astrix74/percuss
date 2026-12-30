"""生成 CT 心脏与躯干的全组合对照，所有真人输入只来自试验组。

由 uv run python -m checks physics 调用，汇入 runs/check/physics.json。
"""

from pathlib import Path

import numpy as np

from percuss.anatomy.sites import DETAILED
from percuss.data.pilot import Pilot
from percuss.run import write_json
from percuss.signal.prepare import duration, qrs_area
from percuss.simulate.batch import Case, collect, generate, physics_root
from percuss.sources import HEARTS

SEED = 20261227
GROUPS = ("right_pvc", "left_pvc", "sinus")
SINUS_LEADS = (("I", 0, 1), ("II", 1, 1), ("V5", 6, 1), ("V6", 7, 1), ("V1", 2, -1))


def sinus_directions(waves: np.ndarray) -> dict[str, float]:
    """沿用候选 B 的 QRS 窗口，按病人逐个导联判断净面积的符号。"""
    area = qrs_area(waves)
    return {
        "sinus_" + name: float(np.mean(area[:, column] * sign > 0))
        for name, column, sign in SINUS_LEADS
    }


def median_correlation(sim: np.ndarray, real: np.ndarray) -> float:
    """计算两组中位波形拼接八个导联后的 Pearson 相关。"""
    a, b = [np.median(values, axis=0).ravel() for values in (sim, real)]
    return float(np.corrcoef(a, b)[0, 1])


def real_groups(pilot: Pilot) -> list[np.ndarray]:
    """两侧宽度用所有可信早搏，正常心跳只取实际检出的记录。"""
    return [
        pilot.ectopic[~pilot.left],
        pilot.ectopic[pilot.left],
        pilot.sinus[pilot.has_sinus],
    ]


def match_sites(pilot: Pilot, samples: dict[str, np.ndarray]) -> list[np.ndarray]:
    """按有明确部位的试验人数抽取两侧模拟波形，每名病人抽一百次。"""
    rng = np.random.default_rng(0)
    site = samples["site"].ravel()
    waves = samples["ectopic"].reshape(-1, 8, 40)
    groups = []
    for left in (False, True):
        selected = pilot.site[(pilot.left == left) & np.isin(pilot.site, DETAILED)]
        labels, counts = np.unique(selected, return_counts=True)
        index = np.concatenate(
            [
                rng.choice(np.flatnonzero(site == k), 100 * int(n))
                for k, n in zip(labels, counts)
            ]
        )
        groups.append(waves[index])
    return [*groups, samples["sinus"]]


def wave_inputs(pilot: Pilot) -> list[np.ndarray]:
    """与按人数抽样的模拟波形使用相同的部位范围。"""
    return [
        pilot.ectopic[(pilot.left == left) & np.isin(pilot.site, DETAILED)]
        for left in (False, True)
    ] + [pilot.sinus[pilot.has_sinus]]


def compare(
    pilot: Pilot, samples: dict[str, np.ndarray], folder: Path
) -> dict[str, float]:
    """比较中位波形与 QRS 宽度，额外保存实际间距和每组宽度以便解释。"""
    from checks.simulation.plots import traces

    simulation = match_sites(pilot, samples)
    real = wave_inputs(pilot)
    result = sinus_directions(samples["sinus"])
    widths = {}
    for key, sim, observed, all_real in zip(
        GROUPS, simulation, real, real_groups(pilot)
    ):
        result[key + "_corr"] = median_correlation(sim, observed)
        pair = [
            float(np.median([duration(w) for w in group])) for group in (sim, all_real)
        ]
        widths[key] = pair
        result[key + "_width"] = abs(pair[0] - pair[1])
    traits = samples["traits"]
    names = samples["trait_names"][0].tolist()
    target = traits[:, names.index("gap")]
    actual = traits[:, names.index("actual_gap")]
    write_json(
        folder / "summary.json",
        {
            "values": result,
            "widths_ms": widths,
            "pilot_directions": sinus_directions(real[-1]),
            "requested_gap_mm": np.quantile(target, [0, 0.5, 1]).tolist(),
            "actual_gap_mm": np.quantile(actual, [0, 0.5, 1]).tolist(),
            "gap_misses": int(np.count_nonzero(abs(target - actual) > 1)),
        },
    )
    traces(simulation, real, folder / "waveforms.png")
    return result


def cohort(data: Path, runs: Path, jobs: int, pilot: Pilot) -> dict[str, float]:
    """每个 CT 心脏与每个躯干各组合一次，共五百二十人。"""
    cases = [
        Case(t * 20 + h, name, t)
        for t in range(26)
        for h, name in enumerate(HEARTS[7:])
    ]
    folder = physics_root(runs) / "cohort"
    generate(data, runs, folder, cases, SEED, jobs)
    return compare(pilot, collect(folder, range(len(cases))), folder)
