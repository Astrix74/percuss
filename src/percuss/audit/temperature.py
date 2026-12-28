"""按病人和错误来源同时留出，比较固定温度、只看把握与六个信号调温。"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from percuss.anatomy.sites import DETAILED

GROUPS = {
    "v25": "height",
    "v50": "height",
    "swap": "swap",
    "low": "pose",
    "upright": "pose",
    "slow": "muscle",
    "plateau": "plateau",
    "no_entry": "layer",
    "cut": "layer",
    "entry7": "layer",
    "entry9": "layer",
}
METHODS = ("raw", "fixed_base", "fixed_other", "confidence", "signals")
EPS = 1e-12


@dataclass(frozen=True)
class Observations:
    """十一部位条件概率和报警信号按心跳对齐，保留原折以排除同一病人。"""

    p: np.ndarray
    signals: np.ndarray
    site: np.ndarray
    fold: np.ndarray
    left: np.ndarray
    predicted_left: np.ndarray

    @property
    def known(self) -> np.ndarray:
        """只在十一类真实部位上学习温度和评估部位。"""
        return np.isin(self.site, DETAILED)

    def training(self, excluded_fold: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """排掉整折后再取训练心跳，−1 表示处理试验组时使用所有模拟折。"""
        mask = self.known & (self.fold != excluded_fold)
        return (
            self.p[mask],
            np.searchsorted(DETAILED, self.site[mask]),
            self.signals[mask],
        )


def objective(
    v: np.ndarray, log_p: np.ndarray, labels: np.ndarray, x: np.ndarray
) -> tuple[float, np.ndarray]:
    """对平均负对数概率求解析梯度。只惩罚信号权重，截断区外温度不再变化。"""
    u = v[0] + x @ v[1:]
    z = log_p * np.exp(-np.clip(u, -2, 3))[:, None]
    prob = softmax(z, axis=1)
    idx = np.arange(len(labels)), labels
    hit = prob[idx]
    loss = -np.log(hit + EPS).mean() + 0.001 * np.dot(v[1:], v[1:])
    grad = (z[idx] - np.sum(prob * z, axis=1)) * hit / (hit + EPS)
    grad[(u < -2) | (u > 3)] = 0
    grad /= len(labels)
    return float(loss), np.r_[grad.sum(), x.T @ grad + 0.002 * v[1:]]


def fit(p: np.ndarray, labels: np.ndarray, x: np.ndarray) -> dict:
    """从 T=1 开始，失败或导数仍大时停止，不使用中途的系数。"""
    result = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        args=(np.log(p + EPS), labels, x),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 1000, "maxls": 50},
    )
    norm = float(np.abs(result.jac).max())
    if (
        not result.success
        or not np.isfinite(result.fun)
        or not np.isfinite(norm)
        or norm > 1e-5
    ):
        raise ArithmeticError(f"报警调温没有收敛，{result.message}，最大梯度 {norm}")
    return {
        "coefficients": result.x.tolist(),
        "iterations": int(result.nit),
        "max_gradient": norm,
        "objective": float(result.fun),
    }


def training_worlds(group: str) -> list[str]:
    """每种错误整组留出，混合和命名永远不参与学习。"""
    return ["base", *(name for name, k in GROUPS.items() if k != group)]


def learn(worlds: dict[str, Observations], fold: int) -> dict:
    """零改动的训练病人确定标准化和门槛。三种跨世界方法共享拟合资料。"""
    base = worlds["base"].training(fold)
    b = base[2]
    mean, sd = b.mean(0), b.std(0)
    if not np.all(sd > 0):
        raise ValueError("零改动训练信号无法标准化")
    fixed = fit(base[0], base[1], b[:, :0])
    fits = {}
    for group in ["all"] if fold == -1 else ["all", *sorted(set(GROUPS.values()))]:
        names = training_worlds(group)
        arrays = [worlds[w].training(fold) for w in names]
        p, y, s = [np.concatenate(grouped) for grouped in zip(*arrays, strict=True)]
        x = (s - mean) / sd
        fits[group] = {
            "worlds": names,
            "samples": len(y),
            "fixed_base": fixed,
            "fixed_other": fit(p, y, x[:, :0]),
            "confidence": fit(p, y, x[:, :1]),
            "signals": fit(p, y, x),
        }
    return {
        "exclude_fold": fold,
        "threshold": np.quantile(b, 0.95, axis=0).tolist(),
        # 左右在全部心跳上判定，零改动的参照人群必须与这个目标相同。
        "side_threshold": np.quantile(
            worlds["base"].signals[worlds["base"].fold != fold], 0.95, axis=0
        ).tolist(),
        "mean": mean.tolist(),
        "sd": sd.tolist(),
        "fits": fits,
    }


def apply(
    obs: Observations, name: str, models: list[dict]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """各心跳只使用与之匹配的留出模型。试验组用全部合规模拟世界拟合的系数。"""
    threshold = {k: np.empty_like(obs.signals) for k in ("threshold", "side_threshold")}
    result = {method: np.empty_like(obs.p) for method in METHODS[1:]}
    used = np.zeros(len(obs.p), int)
    for item in models:
        f = item["exclude_fold"]
        mask = np.ones(len(used), bool) if f == -1 else obs.fold == f
        used[mask] += 1
        for key, values in threshold.items():
            values[mask] = item[key]
        x = (obs.signals[mask] - item["mean"]) / item["sd"]
        group = item["fits"][GROUPS.get(name, "all")]
        for method, probabilities in result.items():
            v = np.array(group[method]["coefficients"])
            log_t = np.clip(v[0] + x[:, : len(v) - 1] @ v[1:], -2, 3)
            probabilities[mask] = softmax(
                np.log(obs.p[mask] + EPS) * np.exp(-log_t)[:, None], axis=1
            )
    if not np.all(used == 1):
        raise ValueError("留出折覆盖错误")
    return threshold, {"raw": obs.p, **result}
