"""只按训练折内的留出概率挑选方法，再把所选规则应用到外折。

由 uv run python -m checks origin 和 origin-final 调用，选择结果分别写入 docs/research/origin-network.json 和 runs/origin/final/。
"""

from collections import Counter
from pathlib import Path

import numpy as np

from percuss.infer.ensemble import calibrate
from percuss.learn.data import Dataset, Labels
from percuss.learn.validation import Fold, folds, temperatures, threshold
from percuss.metrics.classification import nll
from percuss.run import save

# 列表顺序也规定损失相同时的优先级。大网络随机特征不参加挑选。
ORDER = (
    "frequency",
    "yoshida",
    "linear",
    "v4",
    "untrained",
    "candidate1",
    "candidate2",
    "candidate3",
    "candidate4",
)
PACKAGE = tuple("relative" if name == "candidate2" else name for name in ORDER)
Pair = tuple[str, str]


def choose(
    validation: dict[str, np.ndarray], y: Labels, order: tuple[str, ...] = ORDER
) -> tuple[Pair, str]:
    """只比较内折已知部位者的联合损失，平均后的概率不再调温。"""
    known = y.site >= 0
    if not known.any():
        raise ValueError("内折缺少已知部位者。")

    def score(p: np.ndarray) -> float:
        """检查每一行都是有效的十一部位分布。"""
        if p.shape != (len(known), 11) or not (
            np.all(p >= 0) and np.allclose(p.sum(1), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError("内折概率缺失或无效。")
        return nll(p[known], y.site[known])

    loss = {k: score(validation[k]) for k in order}
    a, b = sorted(order, key=loss.__getitem__)[:2]
    loss["candidate6"] = score((validation[a] + validation[b]) / 2)
    return (a, b), min(loss, key=loss.__getitem__)


def select_fold(
    folder: Path, fold: Fold, labels: Labels, *, package: bool = False
) -> tuple[Pair, str]:
    """先读内折并选定方法，随后才取对应的外折概率。"""
    rows = fold.train[fold.validation]
    y = labels.take(rows)
    inner = {}
    order = PACKAGE if package else ORDER
    for name in order:
        with np.load(folder / f"{name}.npz", allow_pickle=False) as z:
            if not np.array_equal(z["validation_rows"], rows):
                raise ValueError("内折留出行号与分折不一致。")
            inner[name] = z["validation"]
    pair, winner = choose(inner, y, order)
    a, b = pair
    inner["candidate6"] = (inner[a] + inner[b]) / 2

    def outside(name: str) -> np.ndarray:
        """取出已选方法的外折概率并检查行号。"""
        with np.load(folder / f"{name}.npz", allow_pickle=False) as z:
            if not np.array_equal(z["rows"], fold.test):
                raise ValueError("外折行号与分折不一致。")
            return z["prob"]

    average = (outside(a) + outside(b)) / 2
    output = ("package_mean", "package") if package else ("candidate6", "procedure")
    for name, source in ((output[0], "candidate6"), (output[1], winner)):
        val = inner[source]
        cut = threshold(val[:, :5].sum(1), y.side == 0)
        save(
            folder / f"{name}.npz",
            rows=fold.test,
            validation_rows=rows,
            validation=val,
            prob=average if source == "candidate6" else outside(source),
            threshold=np.array(cut),
            methods=np.asarray(pair if source == "candidate6" else (source,)),
        )
    if not package:
        # 事后对照只使用原流程的内折结果，不进入任何一轮挑选。
        temps = temperatures(inner["linear"], y)
        (u, v), _ = choose(inner, y, ORDER[:5])
        for name, val, prob in (
            (
                "linear_calibrated",
                calibrate(inner["linear"], temps),
                calibrate(outside("linear"), temps),
            ),
            ("control_mean", (inner[u] + inner[v]) / 2, (outside(u) + outside(v)) / 2),
        ):
            save(
                folder / f"{name}.npz",
                rows=fold.test,
                validation_rows=rows,
                validation=val,
                prob=prob,
                threshold=np.array(threshold(val[:, :5].sum(1), y.side == 0)),
            )
    return pair, winner


def selection(
    root: Path, data: Dataset, repeats: int, *, package: bool = False
) -> dict:
    """逐外折挑选。同一对方法不区分哪一个排第一。"""
    order = PACKAGE if package else ORDER
    counts: dict[str, int] = dict.fromkeys((*order, "candidate6"), 0)
    pairs = Counter()
    for r in range(repeats):
        for i, fold in enumerate(folds(data.test, r)):
            pair, winner = select_fold(
                root / "folds" / f"{r}-{i}", fold, data.labels, package=package
            )
            counts[winner] += 1
            pairs["+".join(sorted(pair, key=order.index))] += 1
    return {"selection_counts": counts, "candidate6_pairs": dict(sorted(pairs.items()))}
