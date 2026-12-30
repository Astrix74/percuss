"""哪一片内膜允许早搏进入快速层，速度该怎样分布？checks cause --part regions 用七种图计算激动时间，统计见 docs/research/cause.json。"""

from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
from scipy.sparse import csr_matrix

from percuss.anatomy.heart import Heart
from percuss.physics.activation import Activation, Tissue, muscle_times


class Entry(Enum):
    """按心室原始网格和瓣膜距离区分四种进入区域。"""

    LOW = "限高"
    OPEN = "全层"
    WALL = "右室外壁"
    DISTAL = "右室外壁，瓣膜附近除外"


class Speed(Enum):
    """速度分别取定稿范围、稀疏区范围或同一分位的两种速度。"""

    UNIFORM = "均匀"
    SLOW = "全层减慢"
    REGIONAL = "按区域疏密"


@dataclass(frozen=True)
class Rule:
    """每组只指定改变的进入范围、速度分布和是否替换浅层心肌。"""

    name: str
    description: str
    entry: Entry
    speed: Speed = Speed.UNIFORM
    shallow: bool = False


RULES = (
    Rule("A", "定稿，只在高度上限以下进入。", Entry.LOW),
    Rule("B", "左右心室处处都能进入。", Entry.OPEN),
    Rule("C", "右室外壁放开，左室和间隔保留上限。", Entry.WALL),
    Rule("C′", "右室外壁放开，肺动脉瓣二十毫米内仍限高。", Entry.DISTAL),
    Rule("D", "沿用 C′，把瓣膜附近的快速层换成浅层心肌。", Entry.DISTAL, shallow=True),
    Rule("E", "沿用 B 的进入区域，快速层整体减慢。", Entry.OPEN, Speed.SLOW),
    Rule(
        "F",
        "沿用 B 的进入区域，心尖和两侧外壁中段传导较快。",
        Entry.OPEN,
        Speed.REGIONAL,
    ),
)


def near_valve(heart: Heart) -> np.ndarray:
    """只在右室标出肺动脉瓣周围二十毫米，边界属于瓣周。"""
    return heart.right & (heart.valve_distance <= 20)


def regions(heart: Heart, tissue: Tissue, rule: Rule) -> tuple[np.ndarray, np.ndarray]:
    """分别返回仍有快速传导的节点和允许从心肌进入的节点。"""
    near = near_valve(heart)
    layer = heart.fast & ~near if rule.shallow else heart.fast
    allowed = heart.coords.z < tissue.entry
    wall = heart.right & ~heart.mesh_left
    if rule.entry is Entry.OPEN:
        return layer, layer
    if rule.entry is Entry.WALL:
        allowed |= wall
    if rule.entry is Entry.DISTAL:
        allowed |= wall & ~near
    return layer, layer & allowed


def speeds(heart: Heart, tissue: Tissue, rule: Rule) -> np.ndarray:
    """保持每人原有的速度分位不变，按解剖坐标在稀疏区与密集区之间切换。"""
    quantile = tissue.purkinje - 1
    if rule.speed is Speed.UNIFORM:
        return np.full(len(heart.nodes), tissue.purkinje)
    sparse = 0.7 + 0.8 * quantile
    if rule.speed is Speed.SLOW:
        return np.full(len(heart.nodes), sparse)
    angle = abs(heart.coords.phi)
    wall = np.where(
        heart.mesh_left, ~heart.right & (angle > np.pi - 0.707), angle < 0.707
    )
    dense = (heart.coords.z < 0.4) | wall
    return np.where(dense, 1 + 0.9 * quantile, sparse)


def muscle(heart: Heart, tissue: Tissue, rule: Rule) -> np.ndarray:
    """只有 D 的瓣周浅层边改顺纤维速度，横向速度保持原值。"""
    normal = muscle_times(heart, tissue)
    if not rule.shallow:
        return normal
    surface = heart.fast & near_valve(heart)
    start, end = heart.edges.T
    shallow = replace(tissue, speed=0.98, ratio=tissue.speed * tissue.ratio / 0.98)
    return np.where(surface[start] & surface[end], muscle_times(heart, shallow), normal)


class Propagation(Activation):
    """只重建传播图，起搏、正常激动和阻滞沿用正式模拟器。"""

    def __init__(self, heart: Heart, tissue: Tissue, rule: Rule) -> None:
        """快速层不得跨越室间隔，跨疏密区的边取两端各走半程的耗时。"""
        self.heart = heart
        self.n = len(heart.nodes)
        self.layer, allowed = regions(heart, tissue, rule)
        start, end = heart.edges.T
        linked = (
            self.layer[start]
            & self.layer[end]
            & (heart.right[start] == heart.right[end])
        )
        first, last = start[linked], end[linked]
        distance = np.linalg.norm(heart.nodes[first] - heart.nodes[last], axis=1)
        speed = speeds(heart, tissue, rule)
        # 匀速规则按原实验直接做除法。只有 F 的边需要先平均两端的单位距离耗时。
        if rule.speed is Speed.REGIONAL:
            fast = distance * (1 / speed[first] + 1 / speed[last]) / 2
        else:
            fast = distance / speed[first]
        ordinary = muscle(heart, tissue, rule)
        enter = np.flatnonzero(allowed).astype(np.int32)
        leave = np.flatnonzero(self.layer).astype(np.int32)
        source = np.r_[start, end, first + self.n, last + self.n, enter, leave + self.n]
        target = np.r_[end, start, last + self.n, first + self.n, enter + self.n, leave]
        cost = np.r_[
            ordinary,
            ordinary,
            fast,
            fast,
            np.full(len(enter), tissue.delay),
            np.full(len(leave), 2.0),
        ]
        self.graph = csr_matrix(
            (cost, (source, target)), shape=(2 * self.n, 2 * self.n)
        )
