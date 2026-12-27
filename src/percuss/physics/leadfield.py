"""用常数三角形边界元求均匀躯干导联场，按第 5.2 节通过互易定理复用。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.ndimage import map_coordinates
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist

from percuss.anatomy.torso import Torso
from percuss.run import save


def boundary(torso: Torso) -> np.ndarray:
    """按 van Oosterom 与 Strackee 的有向立体角公式组装边界方程的转置。"""
    a, b, c = torso.vertices[torso.faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    if np.sum(cross * (a - a.mean(axis=0))) < 0:
        cross = -cross
    center = torso.centers
    n = len(a)
    kernel = np.empty((n, n))
    side_ab, side_bc, side_ca = [
        np.sum((x - y) ** 2, axis=1) for x, y in ((a, b), (b, c), (c, a))
    ]
    for start in range(0, n, 128):
        batch = slice(start, start + 128)
        p = center[batch]
        x, y, z = [cdist(p, q) for q in (a, b, c)]
        numerator = np.sum(a * cross, axis=1) - p @ cross.T
        denominator = x * y * z + 0.5 * (
            (x * x + y * y - side_ab) * z
            + (y * y + z * z - side_bc) * x
            + (z * z + x * x - side_ca) * y
        )
        kernel[batch] = np.arctan2(numerator, denominator) / np.pi
    # 每行立体角权重之和为一，定平均电位为零，消除常数自由度。
    np.fill_diagonal(kernel, 0.0)
    np.fill_diagonal(kernel, 1 - kernel.sum(axis=1))
    return (np.eye(n) - kernel + 1 / n).T


@dataclass(frozen=True)
class BoundaryField:
    """每个躯干只分解一次矩阵，换电极时只解九个右端项。"""

    centers: np.ndarray
    lu: np.ndarray
    pivots: np.ndarray
    sigma: float = 0.2

    @classmethod
    def solve(cls, torso: Torso) -> "BoundaryField":
        """分解边界矩阵，用于直接计算和网格插值。"""
        lu, pivots = lu_factor(boundary(torso), overwrite_a=True)
        return cls(torso.centers, lu, pivots)

    def coefficients(self, electrodes: np.ndarray) -> np.ndarray:
        """向电极所在面注入单位电流，解出各个面的影响系数。"""
        indices = KDTree(self.centers, leafsize=16).query(electrodes)[1]
        rhs = np.zeros((len(self.centers), len(electrodes)))
        rhs[indices, np.arange(len(electrodes))] = 1.0
        return lu_solve((self.lu, self.pivots), rhs)

    def green(self, points: np.ndarray) -> np.ndarray:
        """计算体表方程的自由空间项，长度从毫米换成米。"""
        return 2 / (4 * np.pi * self.sigma * 1e-3) / cdist(points, self.centers)

    def direct(self, electrodes: np.ndarray, points: np.ndarray) -> np.ndarray:
        """不经插值直接计算电位，供旋转不变性与球体验证。"""
        coeff = self.coefficients(electrodes)
        return np.concatenate(
            [
                self.green(points[k : k + 512]) @ coeff
                for k in range(0, len(points), 512)
            ]
        ).T


def cached_boundary(torso: Torso, path: Path) -> BoundaryField:
    """按躯干保存 LU 分解结果，在检查和案例库之间复用。"""
    if not path.exists():
        field = BoundaryField.solve(torso)
        save(path, lu=field.lu, pivots=field.pivots, centers=field.centers)
        return field
    with np.load(path, allow_pickle=False) as archive:
        return BoundaryField(**dict(archive))


class Grid:
    """在心脏活动范围预计算七毫米网格，换姿势后用三次插值读取电位。"""

    def __init__(self, field: BoundaryField, step: float = 7.0) -> None:
        """分批计算格点到体表的影响矩阵，将峰值内存限制在一个躯干。"""
        self.field = field
        self.step = step
        self.origin = np.array([-67.0, -157.0, -117.0])
        self.shape = tuple(
            np.ceil((np.array([147.0, 47.0, 97.0]) - self.origin) / step).astype(int)
            + 1
        )
        points = self.origin + np.indices(self.shape).reshape(3, -1).T * step
        self.matrix = np.empty((len(points), len(field.centers)), dtype=np.float32)
        for k in range(0, len(points), 512):
            self.matrix[k : k + 512] = field.green(points[k : k + 512])

    def potential(self, electrodes: np.ndarray, points: np.ndarray) -> np.ndarray:
        """计算每个细心肌节点对九个电极的电位响应。"""
        coeff = self.field.coefficients(electrodes).astype(np.float32)
        values = (self.matrix @ coeff).T.reshape(len(electrodes), *self.shape)
        xyz = ((points - self.origin) / self.step).T
        return np.stack(
            [map_coordinates(v, xyz, order=3, mode="nearest") for v in values]
        )
