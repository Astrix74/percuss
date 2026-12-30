"""给同一批训练者拟合频率、公式、线性对照和两种小网络。

由 uv run python -m checks origin 调用，留出预测存入 runs/origin/cache/。
"""

from dataclasses import dataclass

import numpy as np

from percuss.infer.ensemble import combine
from percuss.infer.waves import Waves
from percuss.learn.data import Dataset, Labels
from percuss.learn.features import embedding, formula, packaged, untrained
from percuss.learn.linear import PENALTIES, TRUST, Basis, fit, frequency, predict
from percuss.learn.network import Setting
from percuss.learn.validation import Fit, Fold, Method, Neural
from percuss.metrics.classification import nll

OPTIONS = tuple(Setting(s, n) for s in (0, 1, 2) for n in (30, 90))
SEEDS = 5


@dataclass(frozen=True)
class Regression:
    """按三个输出分别拟合，未提供特征时只看人数。公式只拟合左右。"""

    features: np.ndarray | None = None
    score: np.ndarray | None = None

    def branch(
        self, fold: Fold, target: np.ndarray, classes: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """在相同内折上比较惩罚，训练和选择只用本分支已知答案的行。"""
        score = self.score if classes == 2 else None
        options = (
            PENALTIES
            if self.features is not None
            else TRUST
            if score is not None
            else (np.inf,)
        )

        def run(
            a: np.ndarray, test: np.ndarray, penalties: tuple[float, ...]
        ) -> np.ndarray:
            """只用本次训练者估计频率、标准化尺度和降维基底。"""
            a = a[target[a] >= 0]
            y = target[a]
            people = fold.train[a]
            offset = frequency(y, classes)
            za = zb = sa = sb = None
            if self.features is not None and len(a):
                x = self.features
                basis = Basis.of(x[people])
                za, zb = basis.apply(x[people]), basis.apply(x[test])
            if score is not None:
                scale = max(float(np.sqrt(np.mean(score[people] ** 2))), 1e-9)
                sa, sb = score[people] / scale, score[test] / scale
            return np.stack(
                [
                    np.exp(
                        predict(offset, fit(y, offset, sa, za, p, p), sb, zb, len(test))
                    )
                    for p in penalties
                ]
            )

        validation = np.concatenate(
            [run(a, fold.train[b], options) for a, b in fold.inner], axis=1
        )
        truth = target[fold.validation]
        known = truth >= 0
        # 没有同侧留出标签或损失相同，取惩罚最强的一项。
        best = len(options) - 1
        if known.any():
            best -= int(
                np.argmin([nll(v[known], truth[known]) for v in validation[::-1]])
            )
        return validation[best], run(
            np.arange(len(target)), fold.test, (options[best],)
        )[0]

    def fit(self, fold: Fold, y: Labels) -> Fit:
        """左右使用全部标签，两个部位分支只学习各自的命名部位。"""
        side = self.branch(fold, y.side, 2)
        left = self.branch(fold, np.where(y.site < 5, y.site, -1), 5)
        right = self.branch(fold, np.where(y.site >= 5, y.site - 5, -1), 6)
        return Fit(
            combine(side[0], left[0], right[0]), combine(side[1], left[1], right[1])
        )


@dataclass(frozen=True)
class Average:
    """对独立拟合的五组随机特征取联合概率平均。"""

    models: list[Regression]

    def fit(self, fold: Fold, y: Labels) -> Fit:
        """内外留出预测用相同方式平均。"""
        results = [model.fit(fold, y) for model in self.models]
        return Fit(
            np.mean([v.validation for v in results], 0),
            np.mean([v.prob for v in results], 0),
        )


def methods(data: Dataset) -> dict[str, Method]:
    """登记本轮全部做法，随包模型只取未接校准器的特征。"""
    x = data.short.x
    return {
        "frequency": Regression(),
        "yoshida": Regression(score=formula(x)),
        "linear": Regression(x.reshape(len(x), -1).astype(float)),
        "v4": Regression(embedding(packaged(), x)),
        "untrained": Average(
            [Regression(embedding(untrained(i), x)) for i in range(5)]
        ),
        "candidate1": Neural(data.short, OPTIONS, SEEDS),
        "candidate2": Neural(data.long, OPTIONS, SEEDS),
    }


VARIANTS = ("median", "compact", "no_amplitude", "relative")
SHUFFLES = ("shuffle0", "shuffle1", "shuffle2")


def variants(data: Dataset, median: Waves, compact: Waves) -> dict[str, Method]:
    """四个输入变体沿用候选二的设置、种子和训练方式。"""
    long = data.long
    none = Waves(long.x, long.amplitude[:, :0], long.offsets)
    return {
        name: Neural(waves, OPTIONS, SEEDS)
        for name, waves in zip(
            VARIANTS, (median, compact, none, long.relative()), strict=True
        )
    }
