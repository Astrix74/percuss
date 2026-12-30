"""用两类心跳学习左右和同侧部位，每轮每人只贡献一次损失。"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from percuss.infer.network import BATCH, network
from percuss.learn.data import Labels, Waves


@dataclass(frozen=True)
class Setting:
    """一次小网络训练的扰动倍数、轮数和单周期峰值学习率。"""

    strength: int
    epochs: int
    rate: float = 0.004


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


def loss(scores: torch.Tensor, side: torch.Tensor, site: torch.Tensor) -> torch.Tensor:
    """已知部位者计联合负对数概率，其他人只计左右，最后除以总人数。"""
    binary, left, right = scores.split((2, 5, 6), 1)
    value = F.cross_entropy(binary, side, reduction="none")
    for branch, mask, offset in (
        (left, (site >= 0) & (site < 5), 0),
        (right, site >= 5, 5),
    ):
        value = value + F.cross_entropy(
            branch,
            torch.where(mask, site - offset, -1),
            ignore_index=-1,
            reduction="none",
        )
    return value.mean()


def joint(scores: torch.Tensor) -> torch.Tensor:
    """将左右概率分配给对应的五个和六个部位。"""
    binary, left, right = scores.double().split((2, 5, 6), 1)
    p = binary.softmax(1)
    return torch.cat((p[:, :1] * left.softmax(1), p[:, 1:] * right.softmax(1)), 1)


def perturb(x: torch.Tensor, strength: int) -> torch.Tensor:
    """零倍保留原波形，另外两档按随包网络的导联混合和钟形波系数扰动。"""
    if not strength:
        return x
    n, _, length = x.shape
    step = 5 if length == 40 else 4
    centers = torch.linspace(0, length - 1, 9)
    bumps = torch.exp(
        -0.5 * ((torch.arange(length)[None] - centers[:, None]) * step / 17.5) ** 2
    )
    mix = torch.eye(8) + 0.2 * strength * torch.randn(n, 8, 8)
    paired = torch.cat((mix @ x[:, :8], mix @ x[:, 8:]), dim=1)
    return paired + 0.3 * strength * (torch.randn(n, 16, 9) @ bumps)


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


def fit_network(
    waves: Waves,
    people: np.ndarray,
    y: Labels,
    setting: Setting,
    seed: int,
    initial: dict[str, torch.Tensor] | None = None,
) -> Origin:
    """每轮独立抽每人的一拍，打乱病人后按随包网络的单周期学习率训练。"""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    batches = max(1, round(len(people) / 64))
    model = Origin(waves.x.shape[2], waves.amplitude.shape[1], initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, setting.rate, total_steps=setting.epochs * batches
    )
    x, amp = torch.from_numpy(waves.x), torch.from_numpy(waves.amplitude)
    side, site = torch.from_numpy(y.side), torch.from_numpy(y.site)
    rng = np.random.default_rng(seed)
    for _ in range(setting.epochs):
        sampled = torch.from_numpy(
            rng.integers(waves.offsets[people], waves.offsets[people + 1])
        )
        for batch in torch.randperm(len(people)).tensor_split(batches):
            rows = sampled[batch]
            optimizer.zero_grad(set_to_none=True)
            scores = model(perturb(x[rows], setting.strength), amp[rows])
            loss(scores, side[batch], site[batch]).backward()
            optimizer.step()
            schedule.step()
    return model.eval()


def train(
    waves: Waves,
    people: np.ndarray,
    y: Labels,
    test: np.ndarray,
    setting: Setting,
    seed: int,
    initial: dict[str, torch.Tensor] | None = None,
) -> np.ndarray:
    """训练和留出预测使用同一组幅度参数。"""
    waves = waves.standardized(people)
    model = fit_network(waves, people, y, setting, seed, initial)
    return predict(model, waves, test)
