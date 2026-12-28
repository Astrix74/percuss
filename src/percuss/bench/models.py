"""只用模拟训练病人的六十四近邻、残差网络、Transformer 和梯度提升树。"""

from collections.abc import Iterator
from time import perf_counter

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn

from percuss.infer.network import BATCH, augment, probabilities
from percuss.signal.prepare import unit

ROUNDS = {"resnet": (4, 8), "transformer": (4, 8), "trees": (20, 40)}


class Neighbors:
    """在本折全部训练早搏里逐批穷举，48 块合计补一个伪计数。"""

    name = "neighbors"

    def fit(self, x: np.ndarray, patch: np.ndarray, fold: int) -> None:
        """保存本折训练早搏及分块，供近邻检索。"""
        self.bank = torch.from_numpy(unit(x[:, :8]))
        self.patch = patch

    def predict(self, x: np.ndarray) -> np.ndarray:
        """按波形相关性取最近的 64 个训练样本，统计分块概率。"""
        query = torch.from_numpy(unit(x[:, :8]))
        nearest = torch.cat(
            [(q @ self.bank.T).topk(64, dim=1).indices for q in query.split(128)]
        ).numpy()
        counts = np.stack([np.bincount(self.patch[t], minlength=48) for t in nearest])
        return (counts + 1 / 48) / 65


class Residual(nn.Module):
    """保留原波形特征，每个块只学两层卷积带来的修正。"""

    def __init__(self):
        """建立残差网络中保持时间长度不变的两层卷积。"""
        super().__init__()
        self.change = nn.Sequential(
            nn.Conv1d(96, 96, 3, padding=1, bias=False),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Conv1d(96, 96, 3, padding=1, bias=False),
            nn.BatchNorm1d(96),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """将卷积修正加回输入特征，再送入下一层。"""
        return nn.functional.gelu(x + self.change(x))


def resnet() -> nn.Sequential:
    """把时间轴减到十个点，保留各个位置的信息交给全连接层。"""
    return nn.Sequential(
        nn.Conv1d(16, 96, 5, stride=2, padding=2),
        nn.BatchNorm1d(96),
        nn.GELU(),
        Residual(),
        nn.MaxPool1d(2),
        Residual(),
        nn.Flatten(),
        nn.Dropout(0.2),
        nn.Linear(960, 2304),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(2304, 48),
    )


class Transformer(nn.Module):
    """每个时间点对应一个向量，注意力同时看到全部四十个点。"""

    def __init__(self):
        """为波形的每个时间点建立特征和位置编码，接入分块分类器。"""
        super().__init__()
        self.project = nn.Linear(16, 64)
        self.position = nn.Parameter(0.02 * torch.randn(1, 40, 64))
        self.encoder = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=128,
            activation="gelu",
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.AvgPool1d(4),
            nn.Flatten(),
            nn.Linear(640, 320),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(320, 48),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """按时间顺序计算注意力，再汇总为分块分数。"""
        sequence = self.project(x.transpose(1, 2)) + self.position
        return self.head(self.encoder(sequence).transpose(1, 2))


class Network:
    """选参和正式训练沿同一条八轮学习率曲线走，选中四轮就提前停。"""

    def __init__(self, name: str, rounds: int):
        """记录要训练的网络和本折的停止轮次。"""
        self.name = name
        self.rounds = rounds

    def fit(self, x: np.ndarray, patch: np.ndarray, fold: int) -> None:
        """正式考试前按所选轮次完成训练。"""
        for _ in self.stages(x, patch, fold):
            pass

    def stages(self, x: np.ndarray, patch: np.ndarray, fold: int) -> Iterator[int]:
        """每轮训练后交出轮次，供内层验证集比较不同停止点。"""
        seed = 100 + fold
        torch.manual_seed(seed)
        self.model = resnet() if self.name == "resnet" else Transformer()
        inputs = torch.as_tensor(x, dtype=torch.float32)
        labels = torch.as_tensor(patch, dtype=torch.long)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.002)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=0.002,
            epochs=8,
            steps_per_epoch=(len(x) + BATCH - 1) // BATCH,
        )
        start = perf_counter()
        for epoch in range(1, self.rounds + 1):
            self.model.train()
            torch.manual_seed(seed + 10000 * epoch)
            for batch in torch.randperm(len(x)).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(augment(inputs[batch], 2, True))
                nn.functional.cross_entropy(logits, labels[batch]).backward()
                optimizer.step()
                schedule.step()
            self.model.eval()
            print(
                f"{self.name} 第 {fold} 折第 {epoch} 轮，累计 {perf_counter() - start:.1f} 秒。",
                flush=True,
            )
            yield epoch

    def predict(self, x: np.ndarray) -> np.ndarray:
        """按考试批量计算网络的分块概率。"""
        return probabilities(self.model, x)


class Trees:
    """在加过一次模拟器误差的训练心跳上拟合主成分和多分类提升树。"""

    name = "trees"

    def __init__(self, rounds: int):
        """记录本折提升树的训练轮数。"""
        self.rounds = rounds

    def fit(self, x: np.ndarray, patch: np.ndarray, fold: int) -> None:
        """用选定轮数在本折训练集上拟合提升树。"""
        for _ in self.stages(x, patch, fold):
            pass

    def stages(self, x: np.ndarray, patch: np.ndarray, fold: int) -> Iterator[int]:
        """沿用同一组主成分和已有的树，逐次增加轮数供选参。"""
        seed = 100 + fold
        torch.manual_seed(seed)
        inputs = torch.as_tensor(x, dtype=torch.float32)
        noisy = torch.cat([augment(b, 2, True) for b in inputs.split(BATCH)])
        self.pca = PCA(n_components=32, svd_solver="randomized", random_state=seed)
        features = self.pca.fit_transform(noisy.numpy().reshape(len(x), -1))
        self.classifier = HistGradientBoostingClassifier(
            max_leaf_nodes=15,
            max_bins=64,
            learning_rate=0.1,
            warm_start=True,
            random_state=seed,
        )
        for step in ROUNDS[self.name]:
            if step <= self.rounds:
                self.classifier.set_params(max_iter=step, early_stopping=False).fit(
                    features, patch
                )
                yield step

    def predict(self, x: np.ndarray) -> np.ndarray:
        """投影到训练时的主成分，按分块编号填入概率。"""
        features = self.pca.transform(x.reshape(len(x), -1))
        p = np.zeros((len(x), 48))
        p[:, np.asarray(self.classifier.classes_, dtype=int)] = (
            self.classifier.predict_proba(features)
        )
        return p


def trainable(name: str, rounds: int) -> Network | Trees:
    """为内层选参和正式训练创建指定轮数的模型。"""
    return Trees(rounds) if name == "trees" else Network(name, rounds)
