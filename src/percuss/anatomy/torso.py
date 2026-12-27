"""读取躯干表面并把九个电极落在体表，供放置心脏与导联场计算。"""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import KDTree

from percuss.anatomy.heart import section
from percuss.data.fetch import check_zip, verified


@dataclass(frozen=True)
class Torso:
    """记录体表三角形和电极，编号零对应平均躯干。"""

    vertices: np.ndarray
    faces: np.ndarray
    electrodes: np.ndarray

    @property
    def centers(self) -> np.ndarray:
        """返回用于放置电极的三角形中心。"""
        return self.vertices[self.faces].mean(axis=1)

    @property
    def anchor(self) -> np.ndarray:
        """用前两个胸导联的中点定位主动脉瓣。"""
        return self.electrodes[3:5].mean(axis=0)

    def jitter(self, rng: np.random.Generator) -> np.ndarray:
        """按第 4.3 节扰动电极并重新投到最近面心。"""
        pos = self.electrodes + rng.normal(0, 8, self.electrodes.shape)
        centers = self.centers
        return centers[KDTree(centers, leafsize=16).query(pos)[1]]


def load_torso(data: Path, index: int) -> Torso:
    """按 V1 和 V2 中点将第 index 个躯干平移到平均躯干坐标系。"""
    with ZipFile(verified(data, "torsos", "torsoModels.zip")) as archive:
        check_zip(archive)

        def read(name: str) -> Torso:
            """按文件前缀读出网格和九个使用中的电极，忽略右腿地线。"""
            prefix = "torsoModels/" + name + "_"
            raw = archive.read(prefix + "torso_coarse_surface.vtk")
            vertices = section(raw, "POINTS", 3)
            faces = section(raw, "POLYGONS", 4, dtype=np.int32)[:, 1:]
            electrodes = np.loadtxt(
                BytesIO(archive.read(prefix + "electrodes.csv")),
                delimiter=",",
                skiprows=1,
            )[:9]
            centers = vertices[faces].mean(axis=1)
            return Torso(
                vertices,
                faces,
                centers[KDTree(centers, leafsize=16).query(electrodes)[1]],
            )

        mean = read("meantorso")
        if index == 0:
            return mean
        torso = read(f"T_{index:02}")
        shift = mean.anchor - torso.anchor
        return Torso(torso.vertices + shift, torso.faces, torso.electrodes + shift)
