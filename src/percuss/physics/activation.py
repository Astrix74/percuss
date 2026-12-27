"""把心肌和浦肯野层连成有向图，求早搏、正常和束支阻滞的到达时间。"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from percuss.anatomy.heart import Heart


@dataclass(frozen=True)
class Tissue:
    """给出设计第 5.1 节的典型速度、层间延迟和平台期回落比例。"""

    speed: float = 0.75
    ratio: float = 0.42
    purkinje: float = 1.5
    # 早搏逆行进入浦肯野层的高度上限。正式模拟不设上限，只有第 9.2 节的对照会改它。
    entry: float = np.inf
    delay: float = 20.0
    slope: float = 0.25


def muscle_times(heart: Heart, tissue: Tissue) -> np.ndarray:
    """按第 5.1 节的椭球传播公式计算每条边的耗时，两端纤维投影平方取平均。"""
    a, b = heart.edges.T
    delta = heart.nodes[b] - heart.nodes[a]
    length2 = np.einsum("ij,ij->i", delta, delta)
    along2 = 0.5 * sum(
        np.einsum("ij,ij->i", delta, heart.fibers[i]) ** 2 for i in (a, b)
    )
    return (
        np.sqrt(along2 + np.maximum(length2 - along2, 0) / tissue.ratio**2)
        / tissue.speed
    )


class Activation:
    """一个虚拟病人的所有起点共用同一张有向传播图。"""

    def __init__(self, heart: Heart, tissue: Tissue) -> None:
        """心肌向浦肯野层的逆行处处可以但有延迟，反向处处耗时两毫秒。"""
        self.heart = heart
        self.n = n = len(heart.nodes)
        self.layer = layer = heart.fast
        a, b = heart.edges.T
        ordinary = muscle_times(heart, tissue)
        # 第 5.1 节的快速层贴着内膜。薄室间隔两面的节点可能相邻，但连线会穿过普通心肌。
        linked = layer[a] & layer[b] & (heart.right[a] == heart.right[b])
        u, v = a[linked], b[linked]
        fast = np.linalg.norm(heart.nodes[u] - heart.nodes[v], axis=1) / tissue.purkinje
        down = np.flatnonzero(layer).astype(np.int32)
        up = down[heart.coords.z[down] < tissue.entry]
        source = np.concatenate((a, b, u + n, v + n, up, down + n))
        dest = np.concatenate((b, a, v + n, u + n, up + n, down))
        cost = np.concatenate(
            (
                ordinary,
                ordinary,
                fast,
                fast,
                np.full(len(up), tissue.delay),
                np.full(len(down), 2.0),
            )
        )
        self.graph = csr_matrix((cost, (source, dest)), shape=(2 * n, 2 * n))

    def pace(self, sources: np.ndarray) -> np.ndarray:
        """每次从一个心肌节点起搏，返回所有心肌节点的到达时间。"""
        return dijkstra(self.graph, indices=sources)[:, : self.n]

    def origins(
        self, rng: np.random.Generator | None = None
    ) -> list[tuple[np.ndarray, float]]:
        """按第 5.4 节选取五处出发点，每处保留十二个节点及本次出发时间。"""
        heart = self.heart
        coordinates = heart.coords
        eligible = self.layer & (heart.valve_distance > 20) & (coordinates.z < 0.8)
        left = ~heart.right
        # 两个右侧起点用不同心室的环向坐标，必须按原始网格标签分开。
        free = heart.right & ~heart.mesh_left
        septum = heart.right & heart.mesh_left
        result = []
        for surface, angle, z, offset in (
            (left, 1.8, 0.8, 0.0),
            (left, 0.6, 0.8, 10.0),
            (left, -1.8, 0.8, 8.0),
            (free, 0.6, 0.8, 6.0),
            (septum, 0.0, 0.5, 9.0),
        ):
            if rng is not None:
                angle += rng.normal(0, 0.3)
                z += rng.normal(0, 0.05)
                offset += rng.uniform(-4, 4)
            allowed = np.flatnonzero(eligible & surface)
            if len(allowed) < 12:
                raise ValueError("相应内膜面不足十二个合格起点")
            arc = abs(np.angle(np.exp(1j * (coordinates.phi[allowed] - angle))))
            distance = 0.6 * arc + abs(coordinates.z[allowed] - z)
            zone = allowed[np.argsort(distance)[:12]]
            result.append((zone, offset))
        return result

    def branches(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """依次计算左侧三处和右侧两处到各心肌节点的时间，供正常和阻滞检查共用。"""
        result = []
        for zone, offset in self.origins(rng):
            result.append(
                dijkstra(self.graph, indices=zone + self.n, min_only=True)[: self.n]
                + offset
            )
        return np.stack(result)


def earliest(branches: np.ndarray) -> np.ndarray:
    """合并未被阻滞的分支，把第一次心肌激动设为时间零。"""
    activation = branches.min(axis=0)
    return activation - activation.min()
