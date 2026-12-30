"""肺和心腔血液怎样放进同一个躯干？checks cause --part torso 用公开 CT 重建肺形，在 runs/cause/recomputed/ 下保存点云。"""

import gzip
import struct
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.spatial import ConvexHull, Delaunay, KDTree

from percuss.anatomy.heart import Heart
from percuss.anatomy.torso import Torso
from percuss.physics.volume import voxelize
from percuss.run import save

LOBES = (
    "upper_lobe_left",
    "lower_lobe_left",
    "upper_lobe_right",
    "middle_lobe_right",
    "lower_lobe_right",
)


def mask(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """只读 TotalSegmentator 的三维 NIfTI 标注和体素到毫米的变换。"""
    with gzip.open(path) as stream:
        header = stream.read(348)
        dimensions, *shape = struct.unpack_from("<4h", header, 40)
        kind = struct.unpack_from("<h", header, 70)[0]
        if dimensions != 3 or struct.unpack_from("<h", header, 254)[0] <= 0:
            raise ValueError("胸部标注缺少三维坐标。")
        dtype = np.dtype({2: "u1", 4: "<i2", 8: "<i4", 16: "<f4", 512: "<u2"}[kind])
        affine = np.frombuffer(header, "<f4", 12, 280).reshape(3, 4).astype(float)
        stream.seek(int(struct.unpack_from("<f", header, 108)[0]))
        voxels = np.frombuffer(stream.read(), dtype, count=int(np.prod(shape)))
    return voxels.reshape(shape, order="F") > 0, affine


def cloud(folder: Path) -> np.ndarray | None:
    """选肺叶完整且体积在二至八升之间的胸部，坐标转成左、后、上为正。"""
    files = [folder / f"lung_{part}.nii.gz" for part in LOBES] + [
        folder / "heart.nii.gz"
    ]
    if not all(p.is_file() for p in files):
        return None
    lungs, affine = mask(files[0])
    for path in files[1:-1]:
        lungs |= mask(path)[0]
    chest = np.argwhere(lungs)
    heart = np.argwhere(mask(files[-1])[0])
    liters = len(chest) * (abs(np.linalg.det(affine[:, :3])) / 1e6)
    if not len(heart) or not 2 < liters < 8 or heart[:, 2].min() == 0:
        return None
    if chest[:, 2].min() == 0 or chest[:, 2].max() == lungs.shape[2] - 1:
        return None

    def world(points: np.ndarray) -> np.ndarray:
        """使用 CT 给出的毫米尺度，保持心脏与肺的相对距离。"""
        return (points @ affine[:, :3].T + affine[:, 3]) * [-1, -1, 1]

    points = world(chest) - world(heart).mean(0)
    points = points[:: max(1, len(points) // 150000)]
    if points[:, 0].max() >= -points[:, 0].min():
        return None
    return points.astype(np.float32)


def lungs(data: Path, root: Path) -> None:
    """按原顺序取十份合格的胸部标注，供两种网格复用。"""
    if all((root / f"lung-{n}.npz").is_file() for n in range(10)):
        return
    count = 0
    for folder in sorted((data / "totalseg").glob("s*")):
        points = cloud(folder)
        if points is not None:
            save(root / f"lung-{count}.npz", points=points)
            count += 1
            if count == 10:
                return
    raise ValueError("需要十份符合筛选条件的完整胸部标注。")


def fit_lungs(
    torso: Torso, nodes: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """在固定四毫米网格上按胸部宽厚缩放两肺，扣除心脏和胸壁附近的体素。"""
    origin, body = voxelize(torso, 4.0)
    center = nodes.mean(0)
    skin = torso.vertices[abs(torso.vertices[:, 2] - center[2]) < 40]
    middle = points[abs(points[:, 2]) < 40]
    lower = skin[:, :2].min(0) + [28, 22]
    upper = skin[:, :2].max(0) - [28, 38]
    scale = np.minimum((upper - lower) / np.ptp(middle[:, :2], 0), 1.0)
    midpoint = (middle.min(0) + middle.max(0)) / 2
    fitted = points * np.r_[scale, scale.mean()]
    fitted[:, :2] += (lower + upper) / 2 - midpoint[:2] * scale
    fitted[:, 2] += center[2] - 6
    index = np.round((fitted - origin) / 4).astype(int)
    inside = ((index >= 0) & (index < body.shape)).all(1)
    occupied = np.zeros_like(body)
    occupied[tuple(index[inside].T)] = True
    candidates = np.argwhere(binary_dilation(occupied) & body)
    xyz = candidates * 4.0 + origin
    hull = Delaunay(nodes[ConvexHull(nodes).vertices])
    keep = (
        (hull.find_simplex(xyz) < 0)
        & (KDTree(nodes).query(xyz)[0] > 9)
        & (np.asarray(distance_transform_edt(body))[tuple(candidates.T)] * 4 > 18)
    )
    occupied.fill(False)
    occupied[tuple(candidates[keep].T)] = True
    return origin, occupied


def blood_fraction(
    heart: Heart,
    nodes: np.ndarray,
    fine: np.ndarray,
    origin: np.ndarray,
    shape: tuple[int, ...],
    step: float,
) -> np.ndarray:
    """左右室内膜各取凸包，扣除心肌。每格取八个子格估计血液占比。"""
    lower = np.maximum(np.floor((nodes.min(0) - origin) / step).astype(int) - 1, 0)
    upper = np.ceil((nodes.max(0) - origin) / step).astype(int) + 2
    size = upper - lower
    indices = np.indices(tuple(size * 2)).reshape(3, -1).T
    samples = origin + (lower + (indices - 0.5) / 2) * step
    inside = np.zeros(len(samples), bool)
    for side in (~heart.right, heart.right):
        surface = nodes[heart.fast & side]
        cavity = Delaunay(surface[ConvexHull(surface).vertices])
        inside |= cavity.find_simplex(samples) >= 0
    rows = np.flatnonzero(inside)
    distance = KDTree(fine).query(samples[rows], distance_upper_bound=1.2)[0]
    inside[rows[distance < 1.2]] = False
    result = np.zeros(shape)
    region = tuple(slice(a, b) for a, b in zip(lower, upper, strict=True))
    result[region] = inside.reshape(size[0], 2, size[1], 2, size[2], 2).mean((1, 3, 5))
    return result
