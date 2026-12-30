"""按人分内外折，训练折内选择网络设置、温度与判左右的分界线。"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.model_selection import KFold

from percuss.learn.data import Labels, Waves
from percuss.learn.network import Setting, train
from percuss.metrics.classification import nll


@dataclass(frozen=True)
class Fold:
    """外折用总表行号，内折只用训练表的局部行号。"""

    train: np.ndarray
    test: np.ndarray
    inner: tuple[tuple[np.ndarray, np.ndarray], ...]
    seed: int

    @property
    def validation(self) -> np.ndarray:
        """按内折顺序拼接留出行号，试验组永远不在其中。"""
        return np.concatenate([b for _, b in self.inner])


def inner_fold(people: np.ndarray, test: np.ndarray, pilots: int, seed: int) -> Fold:
    """训练表开头的试验组永远参与学习，余下的人分成五折。"""
    pool = np.arange(pilots, len(people))
    inner = tuple(
        (np.r_[np.arange(pilots), pool[u]], pool[v])
        for u, v in KFold(5, shuffle=True, random_state=seed).split(pool)
    )
    return Fold(people, test, inner, seed)


def folds(test: np.ndarray, repeat: int) -> Iterator[Fold]:
    """内外都只随机划分检验组，所有方法共享行号，不用任何标签分层。"""
    pilot, exam = np.flatnonzero(~test), np.flatnonzero(test)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=repeat).split(exam)):
        seed = 20261230 + 1000 * repeat + 100 * i
        people = np.r_[pilot, exam[a]]
        yield inner_fold(people, exam[b], len(pilot), seed)


@dataclass(frozen=True)
class Fit:
    """保存按内折顺序的留出概率、外折概率和选定的训练设置。"""

    validation: np.ndarray
    prob: np.ndarray
    settings: tuple[float, ...] = ()


class Method(Protocol):
    """模型只能接收外折训练标签，输出十一列联合概率。"""

    def fit(self, fold: Fold, y: Labels) -> Fit:
        """用训练折拟合，返回内外两批留出预测。"""
        ...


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


def temperatures(prob: np.ndarray, y: Labels) -> tuple[float, float]:
    """用内折预测最小化两项损失，同侧温度由所有已知部位的人共同确定。"""
    side, left, right = heads(prob)
    known = y.site >= 0

    def optimum(p: np.ndarray, label: np.ndarray) -> float:
        """在对数尺度上找温度，限制极端温度以免零概率。"""
        logp = np.log(p)
        result = minimize_scalar(
            lambda t: nll(softmax(logp / np.exp(t), axis=1), label),
            bounds=(-3, 3),
            method="bounded",
        )
        return float(np.exp(result.x))

    # 按真实侧把另一侧的列排除在归一化外。
    def conditional(t: float) -> float:
        """左右两组各自归一化，再只取真实部位的概率。"""
        p = np.column_stack(
            (
                softmax(np.log(left) / np.exp(t), axis=1),
                softmax(np.log(right) / np.exp(t), axis=1),
            )
        )
        return nll(p[known], y.site[known])

    result = minimize_scalar(conditional, bounds=(-3, 3), method="bounded")
    return optimum(side, y.side), float(np.exp(result.x))


@dataclass(frozen=True)
class Neural:
    """内折用同一个随机起点比较各设置，外折用多个独立种子平均。"""

    waves: Waves
    options: tuple[Setting, ...]
    seeds: int
    initial: tuple[dict[str, torch.Tensor], ...] = ()

    def start(self, number: int) -> dict[str, torch.Tensor] | None:
        """有起始参数时，内外折同一序号都用同一份参数。"""
        if self.initial and len(self.initial) != self.seeds:
            raise ValueError("初始参数份数与种子数不符。")
        return self.initial[number] if self.initial else None

    def tune(
        self, fold: Fold, y: Labels
    ) -> tuple[np.ndarray, Setting, tuple[float, float]]:
        """用内折十一部位损失选设置，在多种子平均后拟合温度。"""
        validation = y.take(fold.validation)
        known = validation.site >= 0

        def inner(option: Setting, number: int) -> np.ndarray:
            """各设置共用第一个种子，只有胜出的设置补齐其余种子。"""
            return np.concatenate(
                [
                    train(
                        self.waves,
                        fold.train[a],
                        y.take(a),
                        fold.train[b],
                        option,
                        fold.seed + 20 * number + i,
                        self.start(number),
                    )
                    for i, (a, b) in enumerate(fold.inner)
                ]
            )

        def score(p: np.ndarray) -> float:
            """用内折标签确定临时温度，按调温后的部位损失比较设置。"""
            return nll(
                calibrate(p, temperatures(p, validation))[known], validation.site[known]
            )

        answers = [inner(option, 0) for option in self.options]
        best = int(np.argmin([score(p) for p in answers]))
        option = self.options[best]
        pooled = np.mean(
            [answers[best], *[inner(option, i) for i in range(1, self.seeds)]], axis=0
        )
        temps = temperatures(pooled, validation)
        return calibrate(pooled, temps), option, temps

    def fit(self, fold: Fold, y: Labels) -> Fit:
        """选定设置后用全部训练者拟合，按内折温度校准外折概率。"""
        validation, option, temps = self.tune(fold, y)
        pred = np.mean(
            [
                train(
                    self.waves,
                    fold.train,
                    y,
                    fold.test,
                    option,
                    fold.seed + 10 + i,
                    self.start(i),
                )
                for i in range(self.seeds)
            ],
            axis=0,
        )
        return Fit(
            validation,
            calibrate(pred, temps),
            (option.strength, option.epochs, *temps, option.rate),
        )


@dataclass(frozen=True)
class Prediction:
    """保留内外折联合概率、训练折学到的分界与设置。"""

    prob: np.ndarray
    threshold: float
    settings: tuple[float, ...]
    validation: np.ndarray


def threshold(p: np.ndarray, left: np.ndarray) -> float:
    """按内折两侧平均准确率挑分界，平手采用最接近一半的值。"""
    values = np.unique(p)
    cuts = np.r_[0.5, 0.0, (values[:-1] + values[1:]) / 2, 1.0]
    pred = p[:, None] >= cuts
    score = pred[left].mean(0) - pred[~left].mean(0)
    return float(cuts[np.lexsort((abs(cuts - 0.5), -score))[0]])


def evaluate(
    method: Method, labels: Labels, fold: Fold, *, shuffle_seed: int | None = None
) -> Prediction:
    """固定训练名单后才允许打乱标签，左右和部位始终一起移动。"""
    rows = fold.train
    if shuffle_seed is not None:
        rows = np.random.default_rng(shuffle_seed).permutation(rows)
    y = labels.take(rows)
    result = method.fit(fold, y)
    cut = threshold(result.validation[:, :5].sum(1), y.side[fold.validation] == 0)
    return Prediction(result.prob, cut, result.settings, result.validation)
