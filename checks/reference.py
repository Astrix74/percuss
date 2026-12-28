"""从平均心脏和平均躯干生成可离线播放的心室网格、激动时间和八导联。"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

from percuss.anatomy.heart import Heart, alignment, load_heart, section
from percuss.anatomy.sites import NAMES
from percuss.anatomy.torso import load_torso
from percuss.physics.activation import Activation
from percuss.physics.ecg import ecg
from percuss.physics.leadfield import Grid, cached_boundary
from percuss.signal.prepare import INDEPENDENT, LEADS
from percuss.simulate.patient import Pose, patient, position
from percuss.sources import heart_vtk, verified

TARGET = Path("viewer/reference.json")


def waveform(weights: np.ndarray, at: np.ndarray, slope: float) -> np.ndarray:
    """把动作电位上升到一半的时刻对齐到节点变色时刻。"""
    # ecg 在起搏前留出 30 ms，17 个采样点的上升段中点还要向后移 8 ms。
    return ecg(weights, at, slope)[INDEPENDENT, 30 + 8 :]


def valve(points: np.ndarray) -> dict:
    """将瓣膜节点投到主平面，沿三十二个方向取外缘，法向朝向心底。"""
    center = points.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(points.T))
    normal = axes[:, 0]
    if normal[2] < 0:
        normal = -normal
    # 固定平面里的零角方向，避免主轴的正负选择改变顶点顺序。
    u = np.cross(normal, [0, 1, 0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    theta = np.arange(32) * np.pi / 16
    directions = np.outer(np.cos(theta), u) + np.outer(np.sin(theta), v)
    xy = (points - center) @ np.stack([u, v], axis=1)
    angle = np.arctan2(xy[:, 1], xy[:, 0])
    distance = np.linalg.norm(xy, axis=1)
    # 每扇区取靠外的半径，避免孤立的瓣膜尖点把相邻环段挤在一起。
    radius = np.array(
        [
            np.quantile(distance[np.cos(angle - a) >= np.cos(np.pi / 16)], 0.9)
            for a in theta
        ]
    )
    radius = (np.roll(radius, 1) + 2 * radius + np.roll(radius, -1)) / 4
    ring = center + directions * radius[:, None]
    return {"ring": ring.round(3).tolist(), "normal": normal.round(6).tolist()}


def surface(data: Path, heart: Heart, rotation: np.ndarray, offset: np.ndarray) -> dict:
    """简化平均心室，把表面和瓣膜都放到计算波形用的躯干坐标系里。"""
    import pyvista as pv

    raw = heart_vtk(verified(data, "hearts", "average.tar.gz"))
    points = section(raw, "POINTS", 3)
    cells = section(raw, "CELLS", 5, dtype=np.int32)[:, 1:]
    tags = section(raw, "SCALARS ID", count=len(cells), dtype=np.int32)
    valves = [
        valve(points[np.unique(cells[tags == tag])] @ rotation.T + offset)
        for tag in (9, 10, 7, 8)
    ]
    indices, inverse = np.unique(cells[np.isin(tags, (1, 2))], return_inverse=True)
    if not np.array_equal(points[indices], heart.fine):
        raise ValueError("平均心脏缓存与原网格不一致。")
    mesh = pv.UnstructuredGrid({pv.CellType.TETRA: inverse.reshape(-1, 4)}, heart.fine)
    wall = mesh.extract_surface(
        algorithm="dataset_surface", pass_pointid=False, pass_cellid=False
    )
    simple = wall.decimate(1 - 5000 / wall.n_cells, volume_preservation=True)
    xyz = (np.asarray(simple.points) @ rotation.T + offset).round(3)
    nodes = KDTree(heart.nodes @ rotation.T + offset).query(xyz)[1]
    labels = heart.site[nodes]
    return {
        "positions": xyz.tolist(),
        "triangles": simple.regular_faces.ravel().tolist(),
        "labels": labels.tolist(),
        "nodes": nodes.tolist(),
        "valves": valves,
    }


def generate(data: Path = Path("data"), runs: Path = Path("runs")) -> dict:
    """每个部位选离中心最近的同部位节点，在典型姿势下共用一份导联场。"""
    heart = load_heart(runs / "hearts/average.npz")
    torso = load_torso(data, 0)
    align = alignment(heart, heart)
    rotation, offset, _ = position(heart, torso, align, Pose())
    mesh = surface(data, heart, rotation, offset)
    grid = Grid(cached_boundary(torso, runs / "fields/0.npz"))
    person = patient(heart, torso, grid, align)
    sources = []
    for i in range(len(NAMES)):
        selected = np.flatnonzero(heart.site == i)
        xyz = heart.nodes[selected]
        sources.append(
            int(selected[np.linalg.norm(xyz - xyz.mean(axis=0), axis=1).argmin()])
        )
    times = Activation(heart, person.tissue).pace(np.array(sources))
    cases = []
    for name, source, at in zip(NAMES, sources, times, strict=True):
        wave = waveform(person.weights, at, person.tissue.slope)
        cases.append(
            {
                "name": name,
                "node": source,
                "origin": (heart.nodes[source] @ rotation.T + offset).round(3).tolist(),
                "times": at[mesh["nodes"]].round(3).tolist(),
                "wave": wave.round(8).tolist(),
            }
        )
    return {**mesh, "leads": [LEADS[i] for i in INDEPENDENT], "cases": cases}


if __name__ == "__main__":
    TARGET.write_text(
        json.dumps(generate(), separators=(",", ":"), allow_nan=False) + "\n"
    )
