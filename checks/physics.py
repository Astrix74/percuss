"""复核解析解、两种独立场算法、刚体旋转和全部心脏的起搏形态。"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from percuss.anatomy.heart import Heart, alignment, load_heart, unit
from percuss.anatomy.torso import Torso, load_torso
from percuss.physics.activation import Activation, Tissue, earliest
from percuss.physics.ecg import ecg
from percuss.physics.leadfield import BoundaryField, Grid, cached_boundary
from percuss.physics.volume import volume_field
from percuss.run import save, write_json
from percuss.signal.prepare import INDEPENDENT, duration, prepare, qrs_area
from percuss.simulate.batch import physics_root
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


def morphology(person: Patient) -> dict[str, int | float | bool]:
    """在同一姿势下做起搏和左右束支阻滞，按导联净面积判定方向。"""
    heart = person.heart
    graph = Activation(heart, person.tissue)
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
    area = np.stack([qrs_area(prepare(record).signal) for record in records])
    old = np.stack([record[INDEPENDENT, 30:170].sum(axis=1) for record in records])
    fraction = []
    for record in records:
        peak = max(0.0, float(record[6].max()))
        fraction.append(peak / (peak - min(0.0, float(record[6].min()))))
    branches = graph.branches()
    normal, left, right = [earliest(b) for b in (branches, branches[3:], branches[:3])]
    ecgs = [waveform(t) for t in (normal, left, right)]
    prepared = [prepare(e, "sinus").signal for e in ecgs]
    base, lb, rb = [duration(wave) for wave in prepared]
    net = qrs_area(prepared[1])
    old_net = ecgs[1][INDEPENDENT, 30:170].sum(axis=1)
    end = int(np.quantile(right, 0.98))
    tail = ecgs[2][6, 30 + int(end * 0.6) : 30 + end].sum()
    return {
        **pacing_directions(area),
        **{key + "_old": value for key, value in pacing_directions(old).items()},
        "rv_ratio": float(np.median(fraction[:24])),
        "lcc_ratio": float(np.median(fraction[24:28])),
        "lcc": bool(np.median(fraction[24:28]) > np.median(fraction[:24])),
        "normal": base,
        "left_width": lb,
        "right_width": rb,
        "left": bool(net[2] < 0 and net[7] > 0 and lb - base >= 30),
        "left_old": bool(old_net[2] < 0 and old_net[7] > 0 and lb - base >= 30),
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
            "rv_down_old",
            "rv_up_old",
            "apex_old",
            "left_old",
        )
    }
    return dict(
        sphere=ref["sphere"],
        volume=max(ref["volume"]),
        rotation=ref["rotation"],
        **values,
    )
