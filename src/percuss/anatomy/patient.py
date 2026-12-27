"""按设计第 4.2 至 4.3 节对齐心脏、放置身体并生成个体差别。"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import numpy as np
from scipy.optimize import OptimizeResult, brentq, minimize_scalar
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation

from percuss.anatomy.heart import Heart
from percuss.anatomy.torso import Torso
from percuss.physics.activation import Tissue
from percuss.physics.leadfield import Grid


@dataclass(frozen=True)
class Patient:
    """保存一个人的传导和电极权重，供其所有模拟心跳共用。"""

    heart: Heart
    weights: np.ndarray
    tissue: Tissue
    traits: dict[str, float]


@dataclass(frozen=True)
class Pose:
    """记录固定轴旋转角度、左右上下平移和目标皮肤距离。"""

    x: float = 0.0
    y: float = -15.0
    z: float = 5.0
    left: float = 0.0
    up: float = 0.0
    gap: float = 35.0


def draw(
    rng: np.random.Generator, shift: np.ndarray | None = None
) -> tuple[Pose, Tissue]:
    """在第 4.3 节范围内均匀取值，微调时只移动参数中心。"""
    lo = np.array([-20, -32, -15, -15, -20, 18, 0.6, 0.36, 1.5, 0.4, 12, 0])
    hi = np.array([20, 2, 25, 15, 15, 52, 0.85, 0.48, 2.6, 0.6, 28, 0.35])
    values = rng.uniform(lo, hi)
    if shift is not None:
        values += shift
    return Pose(*values[:6]), Tissue(*values[6:])


@dataclass(frozen=True)
class HeartFrame:
    """分块时只读心室节点和五个标志点，无需载入传播图和有限元矩阵。"""

    nodes: np.ndarray
    marks: np.ndarray

    @classmethod
    def read(cls, runs: Path, name: str) -> "HeartFrame":
        """从放置心脏使用的同一份解剖缓存读取对齐所需的坐标。"""
        with np.load(runs / "hearts" / f"{name}.npz", allow_pickle=False) as mesh:
            return cls(mesh["nodes"], mesh["marks"])


def alignment(heart: Heart | HeartFrame, mean: Heart | HeartFrame) -> np.ndarray:
    """围绕心室中心最小二乘对齐四瓣膜与心尖，不改变心脏大小。"""
    reference = mean.marks - mean.nodes.mean(axis=0)
    current = heart.marks - heart.nodes.mean(axis=0)
    return Rotation.align_vectors(reference, current)[0].as_matrix()


def position(
    heart: Heart, torso: Torso, align: np.ndarray, pose: Pose
) -> tuple[np.ndarray, np.ndarray, float]:
    """先平移主动脉瓣，再绕心室中心转动，最后寻找满足皮肤距离的最前位置。"""
    center = heart.nodes.mean(axis=0)
    anchor = torso.anchor + [13 + pose.left, 0, -1 + pose.up]
    target = anchor - (heart.marks[0] - center) @ align.T
    rotation = (
        Rotation.from_euler("xyz", [pose.x, pose.y, pose.z], degrees=True).as_matrix()
        @ align
    )
    shift = target - center @ rotation.T
    placed = heart.nodes @ rotation.T + shift
    # 在体表三角形顶点和面心上量距离，区分前胸与后背，避免心脏被放在体外。
    skin = np.vstack((torso.vertices, torso.centers))
    skin = skin[
        (skin[:, 2] > placed[:, 2].min() - 70) & (skin[:, 2] < placed[:, 2].max() + 70)
    ]
    tree = KDTree(placed, leafsize=16)

    def gap(y: float) -> float:
        """只移动体表查询点，避免反复重建心肌节点索引。"""
        sample = skin - [0, y, 0]
        distances = tree.query(sample, distance_upper_bound=80)[0]
        if not np.isfinite(distances).any():
            distances = tree.query(sample)[0]
        return float(distances.min())

    front = skin[:, 1].min() - placed[:, 1].min() + pose.gap
    back = skin[:, 1].max() - placed[:, 1].max() - pose.gap
    y = front
    best = (-1.0, y)
    for _ in range(25):
        actual = gap(y)
        if actual > best[0]:
            best = (actual, y)
        if actual >= pose.gap - 0.1 or y >= back or actual < best[0] - 0.2:
            break
        y += max(0.2, pose.gap - actual)
    if abs(best[0] - pose.gap) > 0.1:
        # 薄胸廓有时连前后两侧各留目标间距都做不到，不能在第一次碰到背部时停止。
        # 先查整个可移动区间，再细化最大间距，避免把穿出胸壁的局部极小值当成结果。
        low, high = front - pose.gap, back + pose.gap
        samples = np.linspace(low, high, 11)
        middle = int(np.argmax([gap(float(y)) for y in samples]))
        optimum = minimize_scalar(
            lambda y: -gap(y),
            bounds=(samples[max(0, middle - 1)], samples[min(10, middle + 1)]),
            method="bounded",
            options={"xatol": 0.05},
        )
        if not isinstance(optimum, OptimizeResult) or not optimum.success:
            raise ArithmeticError("未能求得可用的前后位置")
        y = float(optimum.x)
        if gap(y) > pose.gap and gap(low) < pose.gap:
            y = cast(float, brentq(lambda x: gap(x) - pose.gap, low, y, xtol=0.05))
        best = (gap(y), y)
    shift[1] += best[1]
    return rotation, shift, best[0]


def patient(
    heart: Heart,
    torso: Torso,
    grid: Grid,
    align: np.ndarray,
    rng: np.random.Generator | None = None,
    shift: np.ndarray | None = None,
) -> Patient:
    """求一次心肌权重，保留实际姿势和每个电极的位置。"""
    if rng is None:
        centers = np.array([*asdict(Pose()).values(), *asdict(Tissue()).values()])
        if shift is not None:
            centers += shift
        pose, tissue = Pose(*centers[:6]), Tissue(*centers[6:])
    else:
        pose, tissue = draw(rng, shift)
    rotation, offset, gap = position(heart, torso, align, pose)
    electrodes = torso.electrodes if rng is None else torso.jitter(rng)
    field = grid.potential(electrodes, heart.fine @ rotation.T + offset)
    weights = (heart.transfer.T @ field.T).T
    traits = {
        **asdict(pose),
        **asdict(tissue),
        "actual_gap": gap,
        "depth": float(offset[1]),
    }
    traits.update(
        {
            f"electrode_{i}_{axis}": float(value)
            for i, row in enumerate(electrodes)
            for axis, value in zip("xyz", row)
        }
    )
    return Patient(heart, weights, tissue, traits)
