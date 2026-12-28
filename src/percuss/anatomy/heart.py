"""从 KCL 四腔心网格建立心肌图，缓存一次有限元装配供不同姿势重复使用。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation

from percuss.anatomy.sites import distances, sites
from percuss.run import save
from percuss.sources import heart_vtk, verified


@dataclass(frozen=True)
class Coordinates:
    """保存心室高低、环向和内外坐标，供传导层与起搏定位使用。"""

    z: np.ndarray
    phi: np.ndarray
    rho: np.ndarray


@dataclass(frozen=True)
class Heart:
    """保留一颗心脏的图、位置标签和把细网格电位转到粗节点的算子。"""

    nodes: np.ndarray
    edges: np.ndarray
    fibers: np.ndarray
    coords: Coordinates
    right: np.ndarray
    site: np.ndarray
    valve_distance: np.ndarray
    cavity_distance: np.ndarray
    marks: np.ndarray
    fine: np.ndarray
    transfer: csr_matrix
    mesh_left: np.ndarray

    @property
    def fast(self) -> np.ndarray:
        """两侧心室腔面以内两毫米的心肌均参与快速传导，包括间隔两面和心底。"""
        return self.cavity_distance < 2.0


def wall_path(path: Path) -> Path:
    """单独保留原始网格侧别，使已有传播图和有限元矩阵可以继续使用。"""
    return path.parent / "mesh-labels" / path.name


def mesh_left(cells: np.ndarray, tags: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """接触原网格左室四面体的节点沿用左室的环向坐标，包括间隔右侧面。"""
    return np.isin(vertices, cells[tags == 1])


def section(
    raw: bytes, tag: str, width: int = 1, count: int | None = None, dtype: type = float
) -> np.ndarray:
    """读两个数据源共同使用的 ASCII VTK 数值段。"""
    start = raw.index(tag.encode())
    stop = raw.index(b"\n", start)
    if count is None:
        count = int(raw[start:stop].split()[1])
    offset = stop + 1
    if raw.startswith(b"LOOKUP_TABLE", offset):
        offset = raw.index(b"\n", offset) + 1
    result = np.fromstring(raw[offset:], dtype=dtype, sep=" ", count=count * width)
    return result.reshape(count, width) if width > 1 else result


def coarse_nodes(points: np.ndarray) -> np.ndarray:
    """每个两毫米格子挑出离格心最近的细节点。"""
    voxel = np.floor(points / 2).astype(np.int32)
    distance = np.sum((points - (voxel * 2 + 1)) ** 2, axis=1)
    order = np.lexsort((distance, *voxel.T[::-1]))
    return order[np.r_[True, np.any(np.diff(voxel[order], axis=0), axis=1)]]


def neighbours(nodes: np.ndarray, points: np.ndarray) -> np.ndarray:
    """检查线段三个内点，拒绝跨心腔或跨流出道间隙的边。"""
    tree = KDTree(points, leafsize=16)
    pairs = KDTree(nodes, leafsize=16).query_pairs(
        np.nextafter(5.5, 0), output_type="ndarray"
    )
    for fraction in (0.5, 0.25, 0.75):
        a, b = pairs.T
        sample = nodes[a] * (1 - fraction) + nodes[b] * fraction
        pairs = pairs[tree.query(sample, distance_upper_bound=1.1)[0] < 1.1]
    return pairs.astype(np.int32)


def stiffness(
    points: np.ndarray, cells: np.ndarray, fibers: np.ndarray, nodes: np.ndarray
) -> csr_matrix:
    """用线性四面体装配 -KᵢI，电导率沿用 Grandits 等人的取值（见 docs/specs/physics.md）。"""
    distance, index = KDTree(nodes, leafsize=16).query(points, k=4)
    weights = (distance + 0.05) ** -2
    weights /= weights.sum(axis=1, keepdims=True)
    interpolation = csr_matrix(
        (weights.ravel(), index.ravel(), np.arange(0, 4 * len(points) + 1, 4)),
        shape=(len(points), len(nodes)),
    )
    values = np.empty((len(cells), 4, 4))
    for start in range(0, len(cells), 50000):
        batch = slice(start, start + 50000)
        vertices = points[cells[batch]]
        jac = vertices[:, 1:] - vertices[:, :1]
        volume = abs(np.linalg.det(jac)) / 6
        grad = np.linalg.inv(jac).transpose(0, 2, 1)
        grad = np.concatenate((-grad.sum(axis=1, keepdims=True), grad), axis=1)
        along = np.einsum("bij,bj->bi", grad, fibers[batch])
        # 体积乘两个梯度还剩一维长度，从毫米换成米。
        values[batch] = (
            volume[:, None, None]
            * 1e-3
            * (
                0.06 * (grad @ grad.transpose(0, 2, 1))
                + 0.28 * along[:, :, None] * along[:, None, :]
            )
        )
    row = np.repeat(cells, 4, axis=1).ravel()
    col = np.tile(cells, (1, 4)).ravel()
    matrix = csr_matrix((values.ravel(), (row, col)), shape=(len(points),) * 2)
    return (-matrix @ interpolation).tocsr()


def unit(vectors: np.ndarray) -> np.ndarray:
    """归一纤维方向并保留没有方向信息的零向量。"""
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-10)


def preprocess(raw: bytes, path: Path) -> None:
    """把完整四腔心转成可独立加载的无 pickle 数值文件。"""
    points = section(raw, "POINTS", 3)
    cells = section(raw, "CELLS", 5, dtype=np.int32)[:, 1:]
    tags = section(raw, "SCALARS ID", count=len(cells), dtype=np.int32)
    muscle = np.isin(tags, (1, 2))
    fibers = unit(section(raw, "VECTORS fibres", 3, len(cells))[muscle])
    indices, inverse = np.unique(cells[muscle], return_inverse=True)
    local = inverse.reshape(-1, 4).astype(np.int32)
    fine = points[indices]
    picked = coarse_nodes(fine)
    nodes = fine[picked]
    coords = {
        key.lower(): section(raw, "SCALARS " + key + ".dat", count=len(points))[
            indices[picked]
        ]
        for key in ("Z", "PHI", "RHO")
    }
    del raw
    dl, dr = distances(points, cells, tags, nodes)
    lv = mesh_left(cells, tags, indices[picked])
    right = (dr < dl) | ~lv
    av, pv, mv, tv = [points[np.unique(cells[tags == tag])] for tag in (9, 10, 7, 8)]
    apex = nodes[(coords["z"] >= 0) & (coords["z"] < 0.05)]
    marks = np.stack([landmark.mean(axis=0) for landmark in (av, pv, mv, tv, apex)])
    out = np.where(
        right,
        KDTree(pv, leafsize=16).query(nodes)[0],
        KDTree(av, leafsize=16).query(nodes)[0],
    )
    site = sites(nodes, right, coords["rho"], av, pv)
    node_fibers = np.zeros_like(fine)
    for vertices in local.T:
        np.add.at(node_fibers, vertices, fibers)
    edges = neighbours(nodes, fine)
    graph = csr_matrix(
        (np.ones(len(edges), dtype=bool), tuple(edges.T)), shape=(len(nodes),) * 2
    )
    count, groups = connected_components(graph, directed=False)
    if count > 1:
        raise ValueError(f"{path.stem} 的心肌图不连通，分量大小 {np.bincount(groups)}")
    transfer = stiffness(fine, local, fibers, nodes)
    save(wall_path(path), left=lv)
    save(
        path,
        nodes=nodes,
        edges=edges,
        fibers=unit(node_fibers[picked]),
        right=right,
        site=site,
        valve_distance=out,
        cavity_distance=np.minimum(dl, dr),
        marks=marks,
        fine=fine,
        values=transfer.data,
        indices=transfer.indices,
        indptr=transfer.indptr,
        **coords,
    )


def prepare_heart(data: Path, runs: Path, name: str) -> Path:
    """只对已通过清单校验的压缩包建缓存，续跑时复用已完成的心脏。"""
    path = runs / "hearts" / (name + ".npz")
    if path.exists() and wall_path(path).exists():
        return path
    raw = heart_vtk(verified(data, "hearts", name + ".tar.gz"))
    if not path.exists():
        preprocess(raw, path)
    else:
        # 首次使用旧网格时，只补齐五处起搏所需的原始标签，核对节点顺序再保存。
        points = section(raw, "POINTS", 3)
        cells = section(raw, "CELLS", 5, dtype=np.int32)[:, 1:]
        tags = section(raw, "SCALARS ID", count=len(cells), dtype=np.int32)
        indices = np.unique(cells[np.isin(tags, (1, 2))])
        vertices = indices[coarse_nodes(points[indices])]
        with np.load(path, allow_pickle=False) as archive:
            if not np.array_equal(archive["nodes"], points[vertices]):
                raise ValueError(f"{name} 的原始网格与缓存节点不符")
        save(wall_path(path), left=mesh_left(cells, tags, vertices))
    return path


def load_heart(path: Path) -> Heart:
    """从数值缓存还原心肌图和有限元稀疏矩阵。"""
    with np.load(path, allow_pickle=False) as archive:
        values = dict(archive)
    coords = Coordinates(*(values.pop(key) for key in ("z", "phi", "rho")))
    transfer = csr_matrix(
        tuple(values.pop(key) for key in ("values", "indices", "indptr")),
        shape=(len(values["fine"]), len(values["nodes"])),
    )
    with np.load(wall_path(path), allow_pickle=False) as original:
        return Heart(
            **values, coords=coords, transfer=transfer, mesh_left=original["left"]
        )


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
