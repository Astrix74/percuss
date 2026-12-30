"""让摆放、传导和躯干对照使用相同的虚拟病人和起点。checks cause 的逐拍结果只写到 runs/cause/recomputed/。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from percuss.anatomy.heart import Heart, alignment, load_heart
from percuss.anatomy.sites import DETAILED
from percuss.anatomy.torso import Torso, load_torso
from percuss.physics.activation import Activation, Tissue, earliest
from percuss.physics.ecg import ecg
from percuss.physics.leadfield import Grid, cached_boundary
from percuss.signal.prepare import prepare
from percuss.simulate.patient import Pose, draw, position

RIGHT = DETAILED[DETAILED >= 6]
LEFT = DETAILED[DETAILED < 6]


@dataclass(frozen=True)
class Paths:
    """分开只读的解剖、案例库和本次运行的中间文件。"""

    data: Path
    runs: Path

    @property
    def root(self) -> Path:
        """只在新子目录写入可续算的结果。"""
        return self.runs / "cause/recomputed"

    def heart(self, name: str) -> Heart:
        """装入正式模拟器预处理后的心脏。"""
        return load_heart(self.runs / f"hearts/{name}.npz")

    def grid(self, torso: Torso, number: int) -> Grid:
        """复用预先计算的边界元导联场。"""
        return Grid(cached_boundary(torso, self.runs / f"fields/{number}.npz"))


def pick(
    rng: np.random.Generator, heart: Heart, sites: np.ndarray, inner: bool = False
) -> np.ndarray:
    """按固定部位次序有放回抽两个节点，内膜对照把候选限制在三毫米以内。"""
    nodes = []
    for site in sites:
        allowed = heart.site == site
        if inner:
            allowed &= heart.cavity_distance < 3
        nodes.append(rng.choice(np.flatnonzero(allowed), 2))
    return np.concatenate(nodes)


@dataclass(frozen=True)
class Case:
    """一位虚拟病人的固定解剖、传导参数、姿势、电极和三组起点。"""

    number: int
    heart: Heart
    torso: Torso
    align: np.ndarray
    pose: Pose
    tissue: Tissue
    electrodes: np.ndarray
    right: np.ndarray
    inner: np.ndarray
    left: np.ndarray

    @classmethod
    def draw(cls, paths: Paths, number: int) -> "Case":
        """每个躯干配三人。左侧用独立随机流，保留右侧实验的抽样顺序。"""
        torso_id, repeat = divmod(number, 3)
        torso = load_torso(paths.data, torso_id)
        heart = paths.heart(f"ct{1 + number % 20:02}")
        rng = np.random.default_rng([77, torso_id, repeat])
        pose, tissue = draw(rng)
        electrodes = torso.jitter(rng)
        right = pick(rng, heart, RIGHT)
        inner = pick(rng, heart, RIGHT, True)
        left = pick(np.random.default_rng([78, torso_id, repeat]), heart, LEFT)
        return cls(
            number,
            heart,
            torso,
            alignment(heart, paths.heart("average")),
            pose,
            tissue,
            electrodes,
            right,
            inner,
            left,
        )

    @property
    def sites(self) -> np.ndarray:
        """早搏按右侧六部位、左侧五部位排列。"""
        return self.heart.site[np.r_[self.right, self.left]]

    def placed(self, pose: Pose) -> tuple[np.ndarray, np.ndarray]:
        """按指定姿势把粗细两套心肌节点变换到躯干坐标。"""
        rotation, shift, _ = position(self.heart, self.torso, self.align, pose)
        return (
            self.heart.nodes @ rotation.T + shift,
            self.heart.fine @ rotation.T + shift,
        )

    def weights(self, grid: Grid, pose: Pose, electrodes: np.ndarray) -> np.ndarray:
        """把细网格上的电位插值系数折回粗网格。"""
        _, fine = self.placed(pose)
        return (self.heart.transfer.T @ grid.potential(electrodes, fine).T).T

    def times(self, graph: Activation) -> tuple[np.ndarray, np.ndarray]:
        """每种规则复用相同的早搏节点和正常激动分支扰动。"""
        rng = np.random.default_rng([79, *divmod(self.number, 3)])
        return graph.pace(np.r_[self.right, self.left]), earliest(graph.branches(rng))

    def waves(
        self, weights: np.ndarray, ectopic: np.ndarray, sinus: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """将激动时间转换为与案例库同规格的两类心跳。"""
        pvc = np.stack(
            [prepare(ecg(weights, t, self.tissue.slope)).signal for t in ectopic]
        )
        normal = prepare(ecg(weights, sinus, self.tissue.slope), "sinus").signal
        return pvc, normal
