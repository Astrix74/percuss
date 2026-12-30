"""由心腔和瓣膜确定左右及临床部位，供起点抽样与分块使用。"""

from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

NAMES = (
    "LCC",
    "RCC",
    "LCC-RCC",
    "NCC",
    "AMC",
    "Summit",
    "AC",
    "LC",
    "RC",
    "AnteriorSeptal",
    "PosteriorSeptal",
    "FreeWall",
    "RVOTOther",
    "LV",
    "RV",
)
CHINESE = {
    "LCC": "左冠窦",
    "RCC": "右冠窦",
    "LCC-RCC": "左右冠窦交界",
    "NCC": "无冠窦",
    "AMC": "主动脉瓣与二尖瓣连接处",
    "Summit": "左室顶部",
    "AC": "肺动脉瓣前窦",
    "LC": "肺动脉瓣左窦",
    "RC": "肺动脉瓣右窦",
    "AnteriorSeptal": "右室流出道前间隔",
    "PosteriorSeptal": "右室流出道后间隔",
    "FreeWall": "右室流出道游离壁",
    "RVOTOther": "右室流出道其他",
    "LV": "左室其余位置",
    "RV": "右室其余位置",
}
COUNTS = (1, 1, 1, 1, 2, 1, 2, 2, 2, 2, 2, 3, 2, 14, 12)
PATCH_SITE = np.repeat(np.arange(len(NAMES)), COUNTS)
PATCH_LEFT = (PATCH_SITE < 6) | (PATCH_SITE == 13)
DETAILED = np.array([0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11])


def fit_centers(points: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """在平均心脏朝向上按部位拟合中心，输入以主动脉瓣为原点。"""
    from sklearn.cluster import KMeans

    centers = []
    for site, count in enumerate(COUNTS):
        selected = points[labels == site]
        if len(selected) < count:
            raise ValueError(f"{NAMES[site]} 的训练节点不足以分块")
        if count == 1:
            centers.append(selected.mean(axis=0, keepdims=True))
        else:
            centers.append(
                KMeans(n_clusters=count, random_state=0)
                .set_params(n_init=3)
                .fit(selected)
                .cluster_centers_
            )
    return np.concatenate(centers)


def training_centers(
    runs: Path, hearts: np.ndarray, rotations: dict[str, np.ndarray]
) -> np.ndarray:
    """把训练心脏的节点和主动脉瓣一起转正，只用这些心脏拟合分块。"""
    points = []
    labels = []
    for name in np.unique(hearts):
        with np.load(runs / "hearts" / f"{name}.npz", allow_pickle=False) as mesh:
            points.append((mesh["nodes"] - mesh["marks"][0]) @ rotations[name].T)
            labels.append(mesh["site"])
    return fit_centers(np.concatenate(points), np.concatenate(labels))


def patches(points: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """在转正后的主动脉瓣相对坐标中，给每个起点指派同部位内最近的分块。"""
    from scipy.spatial.distance import cdist

    result = np.full(labels.shape, -1, dtype=np.int64)
    for site in range(len(NAMES)):
        group = labels == site
        candidates = np.flatnonzero(PATCH_SITE == site)
        result[group] = candidates[
            cdist(points[group], centers[candidates]).argmin(axis=1)
        ]
    if np.any(result < 0):
        raise ValueError("存在未识别的部位")
    return result


def distances(
    points: np.ndarray, cells: np.ndarray, labels: np.ndarray, nodes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """在整个网格上找同时接触两个瓣膜的腔面，量出每个节点到两侧的距离。"""
    faces = np.concatenate([np.delete(cells, i, axis=1) for i in range(4)])
    a, b, c = np.sort(faces, axis=1).T
    keys = (a.astype(np.int64) * len(points) + b) * len(points) + c
    _, first, count = np.unique(keys, return_index=True, return_counts=True)
    boundary = first[count == 1]
    surface = faces[boundary]
    tags = labels[boundary % len(labels)]
    edges = np.concatenate((surface[:, :2], surface[:, 1:]))
    graph = csr_matrix(
        (np.ones(len(edges), dtype=bool), edges.T), shape=(len(points),) * 2
    )
    components = connected_components(graph, directed=False)[1][surface[:, 0]]

    def cavity(inlet: int, outlet: int) -> np.ndarray:
        """取相应房室瓣和动脉瓣之间的心肌表面。"""
        shared = np.intersect1d(components[tags == inlet], components[tags == outlet])
        ids = np.unique(surface[np.isin(components, shared) & np.isin(tags, [1, 2])])
        if not len(ids):
            raise ValueError(f"没有识别出瓣膜 {inlet} 和 {outlet} 之间的心腔")
        return KDTree(points[ids], leafsize=16).query(nodes)[0]

    return cavity(7, 9), cavity(8, 10)


def plane(
    nodes: np.ndarray, valve: np.ndarray, other: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """以另一个动脉瓣为零度，向病人左侧量出有符号的方位角。"""
    center = valve.mean(axis=0)
    normal = np.linalg.svd(valve - center, full_matrices=False)[2][-1]
    if normal[2] < 0:
        normal = -normal
    direction = other.mean(axis=0) - center
    direction -= normal * (normal @ direction)
    direction /= np.linalg.norm(direction)
    left = np.cross(normal, direction)
    if left[0] < 0:
        left = -left
    delta = nodes - center
    height = delta @ normal
    angle = np.degrees(np.arctan2(delta @ left, delta @ direction))
    radius = np.median(np.hypot((valve - center) @ left, (valve - center) @ direction))
    return height, angle, np.hypot(delta @ left, delta @ direction), float(radius)


def sites(
    nodes: np.ndarray,
    right: np.ndarray,
    rho: np.ndarray,
    aortic: np.ndarray,
    pulmonary: np.ndarray,
    *,
    right_angle: float = 0,
) -> np.ndarray:
    """按心脏标志点匹配部位，只有命名对照才偏转右侧角度。"""
    h, a, d, r = plane(nodes, aortic, pulmonary)
    left = np.select(
        [
            (rho > 0.6) & (a > 0) & (a < 110) & (d > r + 4) & (h > -14),
            (a <= 150) & (h > -25) & ((a > 100) | ((a > 60) & (h <= -10))),
            (h > -10) & (abs(a) <= 20),
            (h > -10) & (a > 20) & (a <= 100),
            (h > -10) & (a >= -100) & (a < -20),
            h > -10,
        ],
        [5, 4, 2, 0, 1, 3],
        default=13,
    )
    left[d >= r + 14] = 13
    h, a, d, r = plane(nodes, pulmonary, aortic)
    if right_angle:
        a = (a + right_angle + 180) % 360 - 180
    rv = np.select(
        [
            (h > -9) & (abs(a) > 120),
            (h > -9) & (a >= 0),
            h > -9,
            (h > -32) & (a >= 0) & (a <= 90),
            (h > -32) & (a < 0) & (a >= -75),
            h > -32,
            h > -40,
        ],
        [6, 7, 8, 9, 10, 11, 12],
        default=14,
    )
    rv[d >= r + 22] = 14
    return np.where(right, rv, left).astype(np.int16)
