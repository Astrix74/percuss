"""复核解析解、两种独立场算法、刚体旋转和全部心脏的起搏形态。

运行 uv run python -m checks physics 写入 runs/check/physics.json。
"""

import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from checks.report import Check, report
from checks.simulation.comparison import GROUPS, SINUS_LEADS, cohort
from checks.simulation.plots import sheets
from percuss.anatomy.heart import Heart, alignment, load_heart, unit
from percuss.anatomy.torso import Torso, load_torso
from percuss.data.pilot import pilot_ids, read_pilot
from percuss.physics.activation import Activation, Tissue, earliest
from percuss.physics.ecg import ecg
from percuss.physics.leadfield import BoundaryField, Grid, cached_boundary
from percuss.physics.volume import volume_field
from percuss.run import save, write_json
from percuss.signal.prepare import duration, prepare, qrs_area
from percuss.simulate import batch
from percuss.simulate.batch import physics_root, prepare_models
from percuss.simulate.patient import Patient, Pose, patient, position
from percuss.sources import HEARTS


def sphere(radius: float = 150.0, steps: int = 3) -> Torso:
    """细分正二十面体，得到解析解检查用的近球面。"""
    phi = (1 + np.sqrt(5)) / 2
    vertices = unit(
        np.array(
            [
                np.roll([0.0, i, j * phi], k)
                for k in range(3)
                for i in (-1, 1)
                for j in (-1, 1)
            ]
        )
    )
    for _ in range(steps):
        faces = ConvexHull(vertices).simplices
        edges = np.unique(
            np.sort(
                np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])),
                axis=1,
            ),
            axis=0,
        )
        vertices = np.vstack((vertices, unit(vertices[edges].mean(axis=1))))
    faces = ConvexHull(vertices).simplices.copy()
    a, b, c = vertices[faces].transpose(1, 0, 2)
    reverse = np.sum(a * np.cross(b - a, c - a), axis=1) < 0
    faces[reverse] = faces[reverse, ::-1]
    surface = vertices * radius
    selected = np.random.default_rng(42).choice(len(faces), 9, replace=False)
    return Torso(surface, faces, surface[faces[selected]].mean(axis=1))


def relative(actual: np.ndarray, expected: np.ndarray) -> float:
    """以对照波形的二范数为分母计算相对误差。"""
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def sphere_error() -> float:
    """用绝缘均匀球的 Neumann 格林函数检验两百对点源的电位差。"""
    radius = 150.0
    torso = sphere(radius)
    field = BoundaryField.solve(torso)
    rng = np.random.default_rng(0)
    source = unit(rng.normal(size=(200, 3))) * 60 * rng.random((200, 1))
    sink = source + 3 * rng.normal(size=source.shape)
    surface = unit(torso.electrodes) * radius

    def analytic(points: np.ndarray) -> np.ndarray:
        """采用球体对照的闭式解（见 docs/specs/physics.md），公共参考电位在相减后消去。"""
        d = np.linalg.norm(surface[:, None] - points, axis=2)
        log = np.log((radius**2 - surface @ points.T + radius * d) / (2 * radius**2))
        return (2 / d - log / radius) / (4 * np.pi * 0.2e-3)

    predicted = field.direct(torso.electrodes, source) - field.direct(
        torso.electrodes, sink
    )
    exact = analytic(source) - analytic(sink)
    return relative(predicted[1:] - predicted[:1], exact[1:] - exact[:1])


def rotation_error(heart: Heart, torso: Torso) -> float:
    """固定拓扑，整体转动心脏、纤维和体表，再独立重算边界元及心电图。"""

    def trace(h: Heart, s: Torso) -> np.ndarray:
        """用直接求积隔离插值误差，比较同一起点的心电图。"""
        field = BoundaryField.solve(s).direct(s.electrodes, h.fine)
        weights = (h.transfer.T @ field.T).T
        time = Activation(h, Tissue()).pace(np.array([0]))[0]
        return ecg(weights, time, 0.25)

    rotation = Rotation.from_euler("xyz", [26.0, -13.0, 42.0], degrees=True).as_matrix()
    moved = replace(
        heart,
        nodes=heart.nodes @ rotation.T,
        fibers=heart.fibers @ rotation.T,
        marks=heart.marks @ rotation.T,
        fine=heart.fine @ rotation.T,
    )
    surface = replace(
        torso,
        vertices=torso.vertices @ rotation.T,
        electrodes=torso.electrodes @ rotation.T,
    )
    return relative(trace(moved, surface), trace(heart, torso))


def compare_volume(person: Patient, torso: Torso, path: Path) -> list[float]:
    """在同一颗心脏的最低、最高和最左点起搏，比较两种算法的完整十二导联。"""
    heart = person.heart
    if not path.exists():
        rotation, shift, _ = position(heart, torso, alignment(heart, heart), Pose())
        values = volume_field(torso, heart.fine @ rotation.T + shift)
        save(path, weights=(heart.transfer.T @ values.T).T)
    with np.load(path, allow_pickle=False) as archive:
        weights = archive["weights"]
    x, _, z = heart.nodes.T
    times = Activation(heart, person.tissue).pace(
        np.array([z.argmin(), z.argmax(), x.argmax()])
    )
    return [
        relative(
            ecg(weights, t, person.tissue.slope),
            ecg(person.weights, t, person.tissue.slope),
        )
        for t in times
    ]


def pacing_directions(area: np.ndarray) -> dict[str, int | bool]:
    """用两个肢体导联还原 III 和 aVF，按起搏顺序统计流出道和心尖方向。"""
    first, second = area[:, 0], area[:, 1]
    inferior = np.column_stack((second, second - first, second - first / 2))
    return {
        "rv_down": int((area[:24, 2] < 0).sum()),
        "rv_up": int((inferior[:24] > 0).all(axis=1).sum()),
        "apex": bool((inferior[28:] < 0).all()),
    }


def pacing_records(
    person: Patient, graph: Activation
) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    """在指定传播图上模拟同一组起搏与束支阻滞，另给出右束支阻滞的末段位置。"""
    heart = person.heart
    rng = np.random.default_rng(0)
    samples = [
        rng.choice(np.flatnonzero(heart.site == site), 4)
        for site in (6, 7, 8, 9, 10, 11, 0)
    ]
    origins = np.concatenate([*samples, np.argsort(heart.coords.z)[:4]])

    def waveform(times: np.ndarray) -> np.ndarray:
        """用同一个人的导联场和平台期斜率计算每一种起搏。"""
        return ecg(person.weights, times, person.tissue.slope)

    records = [waveform(t) for t in graph.pace(origins)]
    branches = graph.branches()
    normal, left, right = [earliest(b) for b in (branches, branches[3:], branches[:3])]
    ecgs = [waveform(t) for t in (normal, left, right)]
    end = int(np.quantile(right, 0.98))
    return records, ecgs, end


def morphology(person: Patient) -> dict[str, int | float | bool]:
    """用正式传播图检查起搏和阻滞。"""
    return assess(*pacing_records(person, Activation(person.heart, person.tissue)))


def assess(
    records: list[np.ndarray], ecgs: list[np.ndarray], end: int
) -> dict[str, int | float | bool]:
    """对正式图和实验图用同一套导联净面积与宽度标准。"""
    area = np.stack([qrs_area(prepare(record).signal) for record in records])
    fraction = []
    for record in records:
        peak = max(0.0, float(record[6].max()))
        fraction.append(peak / (peak - min(0.0, float(record[6].min()))))
    prepared = [prepare(e, "sinus").signal for e in ecgs]
    base, lb, rb = [duration(wave) for wave in prepared]
    net = qrs_area(prepared[1])
    tail = ecgs[2][6, 30 + int(end * 0.6) : 30 + end].sum()
    return {
        **pacing_directions(area),
        "rv_ratio": float(np.median(fraction[:24])),
        "lcc_ratio": float(np.median(fraction[24:28])),
        "lcc": bool(np.median(fraction[24:28]) > np.median(fraction[:24])),
        "normal": base,
        "left_width": lb,
        "right_width": rb,
        "left": bool(net[2] < 0 and net[7] > 0 and lb - base >= 30),
        "right": bool(tail > 0 and rb - base >= 30),
    }


def physical(data: Path, runs: Path) -> dict[str, float]:
    """逐心脏保存检查原始量，汇总时必须包含全部二十七颗。"""
    directory = physics_root(runs)
    torso = load_torso(data, 0)
    mean = load_heart(runs / "hearts/average.npz")
    grid = Grid(cached_boundary(torso, runs / "fields/0.npz"))
    path = directory / "reference.json"
    if not path.exists():
        reference = patient(mean, torso, grid, alignment(mean, mean))
        volume = compare_volume(reference, torso, directory / "volume.npz")
        print("体积法三处相对误差", volume, flush=True)
        rotation, offset, _ = position(mean, torso, alignment(mean, mean), Pose())
        placed = replace(
            mean,
            nodes=mean.nodes @ rotation.T + offset,
            fine=mean.fine @ rotation.T + offset,
            fibers=mean.fibers @ rotation.T,
            marks=mean.marks @ rotation.T + offset,
        )
        write_json(
            path,
            {
                "sphere": sphere_error(),
                "volume": volume,
                "rotation": rotation_error(placed, torso),
            },
        )
    ref = json.loads(path.read_text())
    scores = []
    for name in HEARTS:
        path = directory / "morphology" / f"{name}.json"
        if not path.exists():
            heart = load_heart(runs / "hearts" / f"{name}.npz")
            result = morphology(patient(heart, torso, grid, alignment(heart, mean)))
            write_json(path, result)
            print(f"{name} 起搏和束支阻滞检查完成", flush=True)
        scores.append(json.loads(path.read_text()))
    values = {
        key: float(np.mean([s[key] for s in scores]))
        / (24 if key.startswith("rv_") else 1)
        for key in (
            "rv_down",
            "rv_up",
            "lcc",
            "apex",
            "left",
            "right",
        )
    }
    return dict(
        sphere=ref["sphere"],
        volume=max(ref["volume"]),
        rotation=ref["rotation"],
        **values,
    )


def requirements(values: dict[str, float]) -> list[Check]:
    """把物理对照和波形指标与 docs/specs/physics.md 中的阈值逐项比较。"""
    rows = [
        Check("球体对解析解", values["sphere"], "≤", 0.01, "%"),
        Check("边界元对体积法（最大）", values["volume"], "≤", 0.10, "%"),
        Check("刚体旋转后心电图变化", values["rotation"], "≤", 0.01, "%"),
    ]
    for name, _, sign in SINUS_LEADS:
        direction = "向上" if sign > 0 else "向下"
        rows.append(
            Check(
                f"正常心跳 {name} {direction}",
                values["sinus_" + name],
                "≥",
                0.75,
                "%",
                "sinus",
            )
        )
    for label, key in (
        ("右室流出道 V1 向下", "rv_down"),
        ("右室流出道 II、III、aVF 向上", "rv_up"),
        ("左冠窦 V1 的 R 波占比更高", "lcc"),
        ("心尖 II、III、aVF 向下", "apex"),
        ("左束支阻滞方向及增宽 ≥ 30 ms", "left"),
        ("右束支阻滞末段及增宽 ≥ 30 ms", "right"),
    ):
        rows.append(Check(label, values[key], "≥", 0.9, "%"))
    for name, key, limit in zip(
        ("右侧早搏", "左侧早搏", "正常心跳"), GROUPS, (0.85, 0.90, 0.70)
    ):
        correlation = "sinus" if key == "sinus" else "required"
        width = "sinus" if key == "sinus" else "pvc_width"
        rows.extend(
            (
                Check(
                    name + "相关", values[key + "_corr"], "≥", limit, group=correlation
                ),
                Check(name + "宽度差", values[key + "_width"], "≤", 12, " ms", width),
            )
        )
    return rows


def physics(data: Path, runs: Path, jobs: int, timing: dict[str, float]) -> bool:
    """物理检查保留每项原始判定，另行决定能否继续和主模型输入。"""
    start = perf_counter()
    prepare_models(data, runs, list(HEARTS), jobs)
    timing["anatomy"] = perf_counter() - start
    start = perf_counter()
    pilot = read_pilot(data, runs)
    # 按固定试验名单中的位置复核未检出的四人。
    order = pilot_ids()
    excluded = {order[i] for i in (1, 12, 27, 48)}
    split_ok = bool(set(pilot.excluded) == excluded and len(pilot.ids) == 80)
    sheets(runs)
    timing["pilot"] = perf_counter() - start
    start = perf_counter()
    base = physical(data, runs)
    timing["physical"] = perf_counter() - start
    start = perf_counter()
    base.update(cohort(data, runs, jobs, pilot))
    timing["cohort"] = perf_counter() - start
    rows = requirements(base)
    rows.insert(
        0,
        Check(
            "试验分拍与原结果一致",
            84 - len(set(pilot.excluded) ^ excluded),
            "=",
            84,
            " 人",
        ),
    )
    eligible = split_ok and all(row.passed for row in rows if row.group == "required")
    sinus = all(row.passed for row in rows if row.group == "sinus")
    if eligible and any(not row.passed for row in rows if row.group == "pvc_width"):
        print("早搏宽度差超过 12 ms，记为未通过，按协议仍可建库和训练。", flush=True)
    if eligible and not sinus:
        print("正常心跳未达标，主模型只看早搏。", flush=True)
    return report(
        "physics",
        runs,
        rows,
        physics_version=batch.PHYSICS_VERSION,
        eligible=eligible,
        use_sinus=sinus,
        hearts=len(HEARTS),
        patients=520,
        torsos=26,
        seed=20261227,
    )
