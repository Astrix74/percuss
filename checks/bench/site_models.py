"""将三种外部方法与本地单拍网络拟合到相同的 11 类，预测只需要早搏波形。

由 uv run python -m checks external-sites 调用，在终端核对或按 --out 写入汇总。
"""

import hashlib
import math
from collections.abc import Callable
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from scipy.signal import resample
from scipy.stats import kurtosis, skew
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from percuss.bench.tasks import CLASSES

UPSTREAM = "acaeaea7819bececc0d9513692cf9608905ec9d78b9b588f69164c923733f09e"
K = len(CLASSES["site11"])
SEED = 10
Predict = Callable[[np.ndarray], np.ndarray]


def twelve(waves: np.ndarray) -> np.ndarray:
    """恢复 12 导联的排列，保留每拍相对幅度。"""
    if waves.ndim != 3 or waves.shape[1:] != (8, 40) or not np.isfinite(waves).all():
        raise ValueError("只接受早搏的八路四十点有限波形")
    i, ii, *v = waves.astype(float).transpose(1, 0, 2)
    return np.stack([i, ii, ii - i, -(i + ii) / 2, i - ii / 2, ii - i / 2, *v], axis=1)


def zheng(waves: np.ndarray) -> np.ndarray:
    """按 Zheng 方案四取峰附近 160 毫秒。越过边界时整体平移，禁止环绕。"""
    x = twelve(waves)
    start = np.clip(x[:, 1].argmax(1) - 16, 0, 8)
    index = start[:, None, None] + np.arange(32)
    return np.take_along_axis(x, index, axis=2).reshape(len(x), 384)


def upf(waves: np.ndarray) -> np.ndarray:
    """按 UPF 的 EXP4 外库路线独立计算 12×6 项形态特征和胸导移行。"""
    chunks = []
    for block in np.array_split(waves, max(1, math.ceil(len(waves) / 256))):
        x = np.asarray(resample(twelve(block), 277, axis=-1))
        scale = np.abs(x).max(axis=-1, keepdims=True)
        x /= np.where(scale == 0, 1, scale)
        r, s = x.max(-1), x.min(-1)
        stats = np.stack(
            [
                r,
                s,
                r / (np.abs(s) + 1e-6),
                np.sqrt((x * x).mean(-1)),
                kurtosis(x, axis=-1),
                skew(x, axis=-1),
            ],
            axis=-1,
        )
        cross = (r[:, 6:] >= np.abs(s[:, 6:])) | (s[:, 6:] == 0)
        first = np.where(cross.any(1), 1 + cross.argmax(1), 6)
        chunks.append(np.column_stack((stats.reshape(len(x), 72), first)))
    return np.vstack(chunks)


def vae_input(waves: np.ndarray) -> np.ndarray:
    """线性插值到作者网络的十二路各一百点。"""
    x = twelve(waves)
    t = np.linspace(0, 39, 100)
    lo = t.astype(int)
    fine = x[:, :, lo] + (t - lo) * (x[:, :, np.ceil(t).astype(int)] - x[:, :, lo])
    return fine.reshape(len(x), 1200).astype(np.float32)


def author_vae(source: Path) -> Any:
    """只加载方案指定且逐字节校验的作者网络。无源码时不自动下载或改用自写模型。"""
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != UPSTREAM:
        raise ValueError("作者 VAE 源文件校验不符")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "models.py"
        path.write_bytes(raw)
        spec = spec_from_file_location("gyawali_vae", path)
        if spec is None or spec.loader is None:
            raise ImportError("作者 VAE 源码无法加载")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.VAE()


def fit_vae(x: np.ndarray, y: np.ndarray, source: Path) -> Predict:
    """固定原 VAE 特征，在训练集上单独拟合 11 类分类头。"""
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    net = author_vae(source)
    inputs = torch.from_numpy(vae_input(x))
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    for _ in range(10):
        first, second = torch.randperm(len(y)), torch.randperm(len(y))
        for i in range(0, len(y), 200):
            a, b = inputs[first[i : i + 200]], inputs[second[i : i + 200]]
            opt.zero_grad()
            p, q, m, n, v, w = net(a, b)
            reconstruction = (p - a).square().sum(1) + (q - b).square().sum(1)
            kl = (v.exp() + m.square() - 1 - v + w.exp() + n.square() - 1 - w).sum(
                1
            ) / 2
            loss = (reconstruction + kl).mean() / 2
            if not torch.isfinite(loss):
                raise ValueError("VAE 训练出现非有限损失")
            loss.backward()
            opt.step()
    net.eval()

    @torch.no_grad()
    def encode(signals: torch.Tensor) -> torch.Tensor:
        """作者 getEncoderOp 引用了未定义的 Q_z1，直接用 Q_z 的均值。"""
        return torch.cat([net.Q_z(batch)[1] for batch in signals.split(200)])

    features = encode(inputs)
    head = nn.Linear(20, K)
    solver = torch.optim.Adam(head.parameters(), lr=0.1, weight_decay=0.001)
    labels = torch.as_tensor(y, dtype=torch.long)
    for _ in range(25):
        solver.zero_grad()
        nn.functional.cross_entropy(head(features), labels).backward()
        solver.step()
    head.eval()

    @torch.no_grad()
    def predict(waves: np.ndarray) -> np.ndarray:
        """只使用确定性的均值，避免按试卷顺序分配噪声。"""
        return head(encode(torch.from_numpy(vae_input(waves)))).softmax(1).numpy()

    return predict


def fit_cnn(x: np.ndarray, y: np.ndarray) -> Predict:
    """复用 Percuss 的卷积主干和学习率日程，移除正常拍与分块监督。"""
    import torch
    from torch import nn

    from percuss.infer.network import BATCH, EPOCHS, network, probabilities

    def inputs(waves: np.ndarray) -> np.ndarray:
        """填零保留主干输入形状。"""
        return np.concatenate([waves, np.zeros_like(waves)], axis=1)

    torch.manual_seed(SEED)
    model = network()
    model[-1] = nn.Linear(192, K)
    train_x = torch.as_tensor(inputs(x), dtype=torch.float32)
    train_y = torch.as_tensor(y, dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.004, total_steps=EPOCHS * math.ceil(len(x) / BATCH)
    )
    for epoch in range(EPOCHS):
        torch.manual_seed(SEED + 10000 * (epoch + 1))
        for batch in torch.randperm(len(y)).split(BATCH):
            opt.zero_grad()
            nn.functional.cross_entropy(
                model(train_x[batch]), train_y[batch]
            ).backward()
            opt.step()
            schedule.step()
    model.eval()
    return lambda waves: probabilities(model, inputs(waves))


def train(name: str, x: np.ndarray, y: np.ndarray, source: Path) -> Predict:
    """训练期不接收试卷，所有输出按原 site11 顺序。"""
    if (
        y.shape != (len(x),)
        or y.dtype.kind not in "iu"
        or not np.array_equal(np.unique(y), np.arange(K))
    ):
        raise ValueError("训练标签须覆盖全部 11 类")
    if name == "zheng":
        rng = np.random.default_rng(SEED)
        size = int(np.bincount(y).max())
        indices = []
        for cls in range(K):
            rows = np.flatnonzero(y == cls)
            indices.extend([rows, rng.choice(rows, size - len(rows), replace=True)])
        selected = np.concatenate(indices)
        trees = ExtraTreesClassifier(
            n_estimators=300, max_features="sqrt", random_state=SEED, n_jobs=1
        )
        trees.fit(zheng(x[selected]), y[selected])
        return lambda waves: np.asarray(trees.predict_proba(zheng(waves)))
    if name == "upf":
        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            OneVsRestClassifier(LogisticRegression(max_iter=1500, random_state=42)),
        )
        pipeline.fit(upf(x), y)
        return lambda waves: pipeline.predict_proba(upf(waves))
    if name == "vae":
        return fit_vae(x, y, source)
    if name == "single-cnn":
        return fit_cnn(x, y)
    raise ValueError("未知部位分类方法")
