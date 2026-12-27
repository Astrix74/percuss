"""生成全组合对照和一轮受限微调，所有真人输入只来自试验组。"""

from pathlib import Path

import numpy as np

from percuss.anatomy.sites import DETAILED
from percuss.data.fetch import HEARTS
from percuss.data.pilot import Pilot
from percuss.physics.simulation import Case, collect, generate, physics_root, range_name
from percuss.run import write_json
from percuss.signal.prepare import duration

SEED = 20261227
GROUPS = ("right_pvc", "left_pvc", "sinus")
SINUS_LEADS = (("I", 0, 1), ("II", 1, 1), ("V5", 6, 1), ("V6", 7, 1), ("V1", 2, -1))


def sinus_directions(waves: np.ndarray) -> dict[str, float]:
    """沿用候选 B 的 QRS 窗口，按病人逐个导联判断净面积的符号。"""
    area = waves[:, :, 2:26].sum(axis=2)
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
    from plots import traces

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


def cohort(
    data: Path, runs: Path, jobs: int, pilot: Pilot, shift: np.ndarray | None = None
) -> dict[str, float]:
    """每个 CT 心脏与每个躯干各组合一次，共五百二十人。"""
    cases = [
        Case(t * 20 + h, name, t)
        for t in range(26)
        for h, name in enumerate(HEARTS[7:])
    ]
    folder = physics_root(runs) / range_name(shift)
    generate(data, runs, folder, cases, SEED, jobs, shift)
    return compare(pilot, collect(folder, range(len(cases))), folder)


def tune(data: Path, runs: Path, jobs: int, pilot: Pilot) -> np.ndarray:
    """按第 5.6 节固定一次六十组搜索，仅按三组相关的算术平均选择。"""
    folder = physics_root(runs) / "tuning"
    rng = np.random.default_rng(SEED)
    # 角度平移不超过五度，位置不超过三毫米；不移动平台期，防止出现上升平台。
    scale = np.array([5, 5, 5, 3, 3, 3, 0.025, 0.015, 0.15, 0.025, 2, 0])
    centers = rng.uniform(-scale, scale, (60, len(scale)))
    cases = [Case(i, HEARTS[7 + i % 20], (i // 20 + i) % 26) for i in range(6000)]
    labels = np.stack(
        [
            rng.choice(
                pilot.site[(pilot.left == left) & np.isin(pilot.site, DETAILED)], 6000
            )
            for left in (False, True)
        ],
        axis=1,
    )
    generate(
        data,
        runs,
        folder,
        cases,
        SEED + 1,
        jobs,
        np.repeat(centers, 100, axis=0),
        labels,
    )
    real = wave_inputs(pilot)
    scores = []
    for start in range(0, 6000, 100):
        batch = collect(folder, range(start, start + 100))
        simulated = [batch["ectopic"][:, 0], batch["ectopic"][:, 1], batch["sinus"]]
        scores.append([median_correlation(x, y) for x, y in zip(simulated, real)])
    best = int(np.argmax(np.mean(scores, axis=1)))
    write_json(
        folder / "selection.json",
        {
            "seed": SEED,
            "centers": centers.tolist(),
            "correlations": scores,
            "best": best,
        },
    )
    return centers[best]
