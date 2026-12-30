"""冻结输入与训练日程，在相同折上拟合外部对照及分层概率校准。"""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.optimize import OptimizeResult, minimize_scalar
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from checks import transfer as tr
from checks.bench.site_models import Predict, author_vae, upf, vae_input, zheng
from checks.transfer_run import fit_single, require, zero_normal
from percuss.infer.network import network, probabilities

VAE = Path("runs/external-sites/upstream/models.py")
SEEDS = (10, 41, 97)
FAMILIES = ("single-cnn", "zheng", "upf", "vae")
ARMS = ("raw", "T", "P", "TP", "W", "WF", "WP")


def seeds(method: str) -> tuple[int, ...]:
    """确定性的逻辑回归每折只拟合一次。"""
    return (42,) if method == "upf" else SEEDS


def cnn_from(path: Path) -> nn.Module:
    """从数值检查点恢复按同一架构拟合的十一类单拍网络。"""
    net = network()
    net[-1] = nn.Linear(192, 11)
    net.load_state_dict(load_file(str(path)))
    return net.eval()


def vae_fit(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[Predict, dict]:
    """只用摘要核验过的普通 VAE，按旧方案重构后单独拟合线性分类头。"""
    torch.manual_seed(seed)
    net = author_vae(VAE)
    signal = torch.from_numpy(vae_input(x))
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
    reconstruction = []
    for _ in range(10):
        first, second = torch.randperm(len(y)), torch.randperm(len(y))
        value = 0.0
        for i in range(0, len(y), 200):
            a, b = signal[first[i : i + 200]], signal[second[i : i + 200]]
            optimizer.zero_grad()
            p, q, m, n, v, w = net(a, b)
            err = (p - a).square().sum(1) + (q - b).square().sum(1)
            kl = (v.exp() + m.square() - 1 - v + w.exp() + n.square() - 1 - w).sum(
                1
            ) / 2
            loss = (err + kl).mean() / 2
            require(torch.isfinite(loss), "VAE 重构失败")
            value += loss.item() * len(a)
            loss.backward()
            optimizer.step()
        reconstruction.append(value / len(y))
    net.eval()

    @torch.no_grad()
    def encode(batch: torch.Tensor) -> torch.Tensor:
        """只取均值，采样噪声不进入分类头。"""
        return torch.cat([net.Q_z(block)[1] for block in batch.split(200)])

    features = encode(signal)
    head = nn.Linear(20, 11)
    solver = torch.optim.Adam(head.parameters(), lr=0.1, weight_decay=0.001)
    labels = torch.as_tensor(y, dtype=torch.long)
    cross_entropy = []
    for _ in range(25):
        solver.zero_grad()
        loss = nn.functional.cross_entropy(head(features), labels)
        require(torch.isfinite(loss), "VAE 分类失败")
        cross_entropy.append(loss.item())
        loss.backward()
        solver.step()
    head.eval()

    @torch.no_grad()
    def predict(waves: np.ndarray) -> np.ndarray:
        """使用开发时固定的十二路插值和编码。"""
        return head(encode(torch.from_numpy(vae_input(waves)))).softmax(1).numpy()

    return predict, {
        "reconstruction": reconstruction,
        "cross_entropy": cross_entropy,
        "parameters": sum(p.numel() for p in [*net.parameters(), *head.parameters()]),
    }


def fit_model(
    method: str, x: np.ndarray, y: np.ndarray, seed: int, checkpoint: Path | None = None
) -> tuple[Predict, dict]:
    """训练期只接收本折训练波形和标签，保留成本及收敛记录。"""
    require(x.shape == (len(y), 8, 40) and np.isfinite(x).all(), "早搏输入出错")
    require(
        np.array_equal(np.unique(y), np.arange(11)) and y.dtype.kind in "iu",
        "训练部位不全",
    )
    if method == "single-cnn":
        model, curve = fit_single(x, y, seed)
        if checkpoint is not None:
            save_file(model.state_dict(), str(checkpoint))
        return (lambda a: probabilities(model, zero_normal(a))), {
            "cross_entropy": curve,
            "parameters": sum(p.numel() for p in model.parameters()),
        }
    if method == "vae":
        return vae_fit(x, y, seed)
    if method == "upf":
        classifiers = OneVsRestClassifier(
            LogisticRegression(max_iter=1500, random_state=42)
        )
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            classifiers,
        )
        pipe.fit(upf(x), y)
        steps = []
        for fitted in classifiers.estimators_:
            if not isinstance(fitted, LogisticRegression):
                raise TypeError("类别模型未拟合成逻辑回归")
            steps.append(int(fitted.n_iter_[0]))
        require(max(steps) < 1500, "特征分类器未收敛")
        return (lambda a: pipe.predict_proba(upf(a))), {"solver_iterations": steps}
    if method == "zheng":
        rng = np.random.default_rng(seed)
        n = int(np.bincount(y).max())
        blocks = []
        for label in range(11):
            k = np.flatnonzero(y == label)
            blocks.extend([k, rng.choice(k, n - len(k), replace=True)])
        idx = np.concatenate(blocks)
        forest = ExtraTreesClassifier(
            n_estimators=300, max_features="sqrt", random_state=seed, n_jobs=1
        )
        forest.fit(zheng(x[idx]), y[idx])
        return (lambda a: np.asarray(forest.predict_proba(zheng(a)))), {
            "trees": len(forest.estimators_),
            "nodes": sum(m.tree_.node_count for m in forest.estimators_),
            "oversampled_n": len(idx),
        }
    raise ValueError("不支持的拟合方法")


def calibrate(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """只对开发人群拟合两个标量，分别最小化全局和同侧负对数概率。"""
    require(np.array_equal(np.unique(y), np.arange(11)), "开发组部位不全")
    require(len(p) == len(y), "开发样本数不一致")
    logp = np.log(np.maximum(tr.normalize(p), tr.EPS))

    def optimize(conditional: bool) -> float:
        """优化时可以使用开发组真侧。应用时同时变换两侧。"""
        logits = np.where(
            (tr.LEFT[y, None] == tr.LEFT) | (not conditional), logp, -np.inf
        )

        def objective(beta: float) -> float:
            """稳定计算目标，不用试卷设阈值。"""
            a = softmax(beta * logits, axis=1)
            return float(-np.log(a[np.arange(len(y)), y]).mean())

        result = minimize_scalar(
            objective, method="bounded", bounds=(0.05, 3.0), options={"xatol": 1e-9}
        )
        if not isinstance(result, OptimizeResult):
            raise TypeError("优化器返回了未知结果")
        require(result.success and np.isfinite(result.fun), "校准未收敛")
        return float(result.x)

    return optimize(False), optimize(True)


def transforms(
    p: np.ndarray, prior: np.ndarray, beta: float, within: float
) -> dict[str, np.ndarray]:
    """条件变换保留每侧总概率，全局变换在所有部位共同归一。"""
    require(
        0 < beta <= 3
        and 0 < within <= 3
        and prior.shape == (11,)
        and np.all(prior > 0)
        and abs(prior.sum() - 1) < 1e-12,
        "校准参数无效",
    )
    raw = tr.normalize(p)
    q = tr.normalize(np.maximum(raw, tr.EPS))
    logp = np.log(q)
    logprior = np.log(prior)
    out = {
        "raw": raw,
        "T": softmax(beta * logp, axis=1),
        "P": softmax(logp + logprior, axis=1),
        "TP": softmax(beta * logp + logprior, axis=1),
    }
    for key in ("W", "WF", "WP"):
        out[key] = np.zeros_like(q)
    for side in (tr.LEFT, ~tr.LEFT):
        mass = q[:, side].sum(1, keepdims=True)
        scaled = within * logp[:, side]
        out["W"][:, side] = mass * softmax(scaled, axis=1)
        out["WF"][:, side] = mass * softmax(logprior[side])
        out["WP"][:, side] = mass * softmax(scaled + logprior[side], axis=1)
        for key in ("W", "WF", "WP"):
            require(
                np.max(abs(mass[:, 0] - out[key][:, side].sum(1))) < 1e-11, "侧概率改变"
            )
        require(
            np.array_equal(out["W"][:, side].argmax(1), q[:, side].argmax(1)),
            "同侧排名漂移",
        )
    for vec in out.values():
        tr.normalize(vec)
    before = np.argsort(-q, kind="stable", axis=1)[:, :3]
    after = np.argsort(-out["T"], kind="stable", axis=1)[:, :3]
    require(np.array_equal(before, after), "全局温度改变了平滑后的前三名")
    return out
