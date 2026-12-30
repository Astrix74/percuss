"""读取小网络各个种子的权重，按人平均联合概率并分别校准左右和部位。"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.special import softmax
from torch import nn

from percuss.infer.structure import BATCH, network
from percuss.infer.waves import Waves


class Origin(nn.Module):
    """沿用随包网络的卷积层，将可选的幅度信息和卷积输出一起交给全连接层。"""

    def __init__(
        self, length: int, extra: int, initial: dict[str, torch.Tensor] | None = None
    ):
        """两次池化后向下取整，最后十三列分别给出二、五、六类分数。"""
        super().__init__()
        self.body = network()[:-6]
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(96 * (length // 4) + extra, 192),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(192, 13),
        )
        if initial is not None:
            # 由原结构严格检查全部起始权重，再拷贝卷积主干和 192 维隐层。
            base = network()
            base.load_state_dict(initial, strict=True)
            self.body.load_state_dict(base[:-6].state_dict())
            self.head[1].load_state_dict(base[-4].state_dict())

    def forward(self, x: torch.Tensor, amplitude: torch.Tensor) -> torch.Tensor:
        """将同一次早搏的两类特征拼在一起。"""
        return self.head(torch.cat((self.body(x).flatten(1), amplitude), 1))


def joint(scores: torch.Tensor) -> torch.Tensor:
    """将左右概率分配给对应的五个和六个部位。"""
    binary, left, right = scores.double().split((2, 5, 6), 1)
    p = binary.softmax(1)
    return torch.cat((p[:, :1] * left.softmax(1), p[:, 1:] * right.softmax(1)), 1)


@torch.no_grad()
def predict(model: Origin, waves: Waves, people: np.ndarray) -> np.ndarray:
    """先逐拍算联合概率，再对每人所有早搏做算术平均。"""
    model.eval()
    offsets = waves.offsets
    rows = np.concatenate(
        [np.arange(int(offsets[i]), int(offsets[i + 1])) for i in people]
    )
    x = torch.from_numpy(waves.x[rows])
    amp = torch.from_numpy(waves.amplitude[rows])
    prob = torch.cat(
        [
            joint(model(a, b))
            for a, b in zip(x.split(BATCH), amp.split(BATCH), strict=True)
        ]
    ).numpy()
    counts = np.diff(offsets)[people]
    return np.add.reduceat(prob, np.cumsum(counts) - counts, axis=0) / counts[:, None]


def heads(prob: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从联合概率分解出左右、给定左侧和给定右侧的三个分布。"""
    left, right = prob[:, :5], prob[:, 5:]
    side = np.column_stack((left.sum(1), right.sum(1)))
    return side, left / side[:, :1], right / side[:, 1:]


def combine(side: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """分别乘上所属侧的概率。"""
    return np.column_stack((side[:, :1] * left, side[:, 1:] * right))


def calibrate(prob: np.ndarray, temperatures: tuple[float, float]) -> np.ndarray:
    """对分解后的左右与同侧部位分别调温。"""
    a, b = temperatures
    side, left, right = heads(prob)
    return combine(
        softmax(np.log(side) / a, axis=1),
        softmax(np.log(left) / b, axis=1),
        softmax(np.log(right) / b, axis=1),
    )


@dataclass(frozen=True)
class Ensemble:
    """同一输入上的多个起点网络。先对种子取平均，再按两个温度校准。"""

    models: nn.ModuleList
    center: np.ndarray
    scale: np.ndarray
    temperatures: tuple[float, float]
    length: int

    def predict(self, waves: Waves) -> np.ndarray:
        """用训练阶段的尺度处理新输入，按人输出十一部位联合概率。"""
        if (
            waves.amplitude.shape[1] != len(self.center)
            or waves.x.shape[2] != self.length
        ):
            raise ValueError("波形长度或幅度列数与训练输入不符。")
        x = waves.normalize(self.center, self.scale)
        people = np.arange(len(x.offsets) - 1)
        prob = np.mean(
            [predict(cast(Origin, m), x, people) for m in self.models], axis=0
        )
        return calibrate(prob, self.temperatures)

    @classmethod
    def read(cls, folder: Path) -> "Ensemble":
        """按记录的维数重建网络，并严格检查每个种子的张量。"""
        meta = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
        length, seeds = meta["length"], tuple(meta["seeds"])
        center = np.asarray(meta["center"], dtype=float)
        models = nn.ModuleList([Origin(length, len(center)) for _ in seeds])
        models.load_state_dict(load_file(folder / "weights.safetensors"), strict=True)
        models.eval()
        return cls(
            models,
            center,
            np.asarray(meta["scale"]),
            tuple(meta["temperatures"]),
            length,
        )


def replay(folder: Path, inputs: dict[str, Waves]) -> np.ndarray:
    """按组合清单载入各方法，平均各自已经校准的联合概率。"""
    meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    return np.mean(
        [
            Ensemble.read(folder / name).predict(inputs[name])
            for name in meta["methods"]
        ],
        axis=0,
    )
