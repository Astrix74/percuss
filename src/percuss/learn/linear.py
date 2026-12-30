"""为 checks value 和 checks origin 拟合频率与带惩罚的线性对照，返回对数概率供各自汇总。"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import OptimizeResult, minimize
from scipy.special import log_softmax

TRUST = (1.0, 10.0, 100.0, np.inf)
PENALTIES = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, np.inf)


@dataclass(frozen=True)
class Basis:
    """把波形标准化后换到训练样本张成的空间，结果相同而未知数更少。"""

    mean: np.ndarray
    scale: np.ndarray
    axes: np.ndarray

    @classmethod
    def of(cls, x: np.ndarray) -> "Basis":
        """只用训练者的波形求均值、幅度和方向。"""
        mean, scale = x.mean(0), x.std(0)
        scale = np.where(scale < 1e-9, 1.0, scale)
        _, size, axes = np.linalg.svd((x - mean) / scale, full_matrices=False)
        return cls(mean, scale, axes[size > 1e-9 * max(size[0], 1e-300)])

    def apply(self, x: np.ndarray) -> np.ndarray:
        """用训练者的均值和幅度处理任意病人。"""
        return (x - self.mean) / self.scale @ self.axes.T


def frequency(y: np.ndarray, classes: int) -> np.ndarray:
    """人数加一后的对数比例，没抽到的部位也有合理的小概率。"""
    counts = np.bincount(y, minlength=classes) + 1
    return np.log(counts / counts.sum())


def fit(
    y: np.ndarray,
    offset: np.ndarray,
    s: np.ndarray | None,
    z: np.ndarray | None,
    penalty: float,
    trust: float = 1.0,
) -> tuple[float, np.ndarray, np.ndarray | None]:
    """最小化带惩罚的损失，返回网络系数、截距和波形权重。惩罚为无穷大时关闭对应的一项。"""
    n, k = len(y), len(offset)
    if s is not None and not np.isfinite(trust):
        s = None
    if z is not None and not np.isfinite(penalty):
        z = None
    if s is None and z is None:
        return 0.0, np.zeros(k), None
    truth = np.eye(k)[y]
    rows = np.zeros((n, k)) if s is None else s
    # 按各方向的大小缩放未知数，只加快收敛，不改变最优解。
    hold = trust if s is not None else 1.0
    step = None if z is None else 1 / np.sqrt((z**2).sum(0) / k + penalty)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        """同时给出目标值和梯度。"""
        h, b = theta[0], theta[1 : k + 1]
        logits = offset + b + h * rows
        w = None
        if z is not None and step is not None:
            w = theta[k + 1 :].reshape(-1, k) * step[:, None]
            logits = logits + z @ w
        logp = log_softmax(logits, axis=1)
        value = -logp[np.arange(n), y].sum() + 0.5 * (hold * h * h + b @ b)
        error = np.exp(logp) - truth
        grad = [np.array([(error * rows).sum() + hold * h]), error.sum(0) + b]
        if z is not None and step is not None and w is not None:
            value += 0.5 * penalty * (w**2).sum()
            grad.append(((z.T @ error + penalty * w) * step[:, None]).ravel())
        return float(value), np.concatenate(grad)

    size = 1 + k + (0 if z is None else z.shape[1] * k)
    bounds = [(0.0, None)] + [(None, None)] * (size - 1)
    result = minimize(
        objective,
        np.zeros(size),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-6},
    )
    if not isinstance(result, OptimizeResult) or not np.isfinite(result.fun):
        raise ArithmeticError("拟合没有得到有限结果")
    if result.nit >= 2000:
        raise ArithmeticError("拟合没有收敛")
    theta = result.x
    w = None if step is None else theta[k + 1 :].reshape(-1, k) * step[:, None]
    return float(theta[0]), theta[1 : k + 1], w


def predict(
    offset: np.ndarray,
    fitted: tuple[float, np.ndarray, np.ndarray | None],
    s: np.ndarray | None,
    z: np.ndarray | None,
    n: int,
) -> np.ndarray:
    """返回每个人在各部位上的对数概率。"""
    h, b, w = fitted
    logits = np.tile(offset + b, (n, 1))
    if s is not None:
        logits = logits + h * s
    if z is not None and w is not None:
        logits = logits + z @ w
    return log_softmax(logits, axis=1)
