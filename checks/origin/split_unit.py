"""只把分折单位从人换成心搏，首选准确率差多少？

uv run python -m checks split-unit 把逐拍命中写到 runs/origin/split-unit/，
只把汇总写到 docs/research/split-unit.json。
"""

import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from percuss.learn.data import Dataset
from percuss.learn.records import dataset
from percuss.metrics.bootstrap import Sample, interval, weights
from percuss.run import save, write_json

REPEATS = 5
PERMUTATIONS = 20
UNITS = ("person", "beat")
METHODS = ("extra_trees", "logistic", "frequency")


@dataclass(frozen=True)
class Beats:
    """每一行是一拍，标签和试验组标记仍按人保存。"""

    x: np.ndarray
    person: np.ndarray
    labels: np.ndarray
    test: np.ndarray

    @classmethod
    def known(cls, data: Dataset) -> "Beats":
        """两组都只用部位已知者。取长窗前八个通道，排除反复出现的同一份正常波形。"""
        known = data.labels.site >= 0
        counts = np.diff(data.long.offsets)
        use = np.repeat(known, counts)
        x = data.long.x[use, :8].reshape(int(use.sum()), -1)
        return cls(
            x,
            np.repeat(np.arange(known.sum()), counts[known]),
            data.labels.site[known],
            data.test[known],
        )

    def shuffled(self, seed: int) -> np.ndarray:
        """先在人之间置换标签，两组互不交换，再按原来的归属展开到各拍。"""
        rng = np.random.default_rng(seed)
        labels = self.labels.copy()
        for keep in (~self.test, self.test):
            labels[keep] = rng.permutation(labels[keep])
        return labels

    def folds(self, labels: np.ndarray, unit: str, seed: int) -> np.ndarray:
        """只划分检验组，试验组固定记作负一。少于五人的部位分散到尽量多的折。"""
        if unit == "person":
            rows = np.flatnonzero(self.test)
            target = labels
        else:
            rows = np.flatnonzero(self.test[self.person])
            target = labels[self.person]
        assignment = np.full(len(target), -1, dtype=int)
        split = StratifiedKFold(5, shuffle=True, random_state=seed)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="The least populated class in y has only"
            )
            for i, (_, held) in enumerate(split.split(rows, target[rows])):
                assignment[rows[held]] = i
        return assignment[self.person] if unit == "person" else assignment


def evaluate(beats: Beats, seed: int, shuffle: bool) -> dict[str, np.ndarray]:
    """两种分组共用标签和树种子。默认一百次迭代时两种分组各有二十五折未收敛，
    因此只提高迭代上限，保留原惩罚和停止容差，并逐折记录收敛警告。
    """
    labels = beats.shuffled(seed) if shuffle else beats.labels
    y = labels[beats.person]
    exam = beats.test[beats.person]
    result = {}
    for unit in UNITS:
        assignment = beats.folds(labels, unit, seed)
        result[f"fold_{unit}"] = assignment[exam]
        predictions = {
            name: np.full(len(y), -1) for name in (METHODS[:1] if shuffle else METHODS)
        }
        for fold in range(5):
            held = assignment == fold
            train = ~held
            model = ExtraTreesClassifier(n_estimators=500, random_state=5 * seed + fold)
            model.fit(beats.x[train], y[train])
            predictions["extra_trees"][held] = model.predict(beats.x[held])
            if not shuffle:
                # alpha 是 C 的倒数。保持 L2 惩罚，C 仍为一。
                linear = make_pipeline(
                    StandardScaler(), LogisticRegression(alpha=1.0, max_iter=5000)
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    linear.fit(beats.x[train], y[train])
                key = f"unconverged_{unit}"
                result.setdefault(key, np.zeros(5, bool))[fold] = any(
                    issubclass(w.category, ConvergenceWarning) for w in caught
                )
                predictions["logistic"][held] = linear.predict(beats.x[held])
                predictions["frequency"][held] = np.bincount(y[train]).argmax()
        for name, prediction in predictions.items():
            if np.any(prediction[exam] < 0):
                raise ValueError("检验组的心搏没有全部得到预测。")
            result[f"{name}_{unit}"] = prediction[exam] == y[exam]
    return result


def accuracy(
    hit: np.ndarray, person: np.ndarray, counts: np.ndarray
) -> dict[str, np.ndarray]:
    """先平均各次分法，再分别按人等权、按拍等权。两种算法都按人重抽。"""
    correct = hit.mean(0)
    rates = np.bincount(person, weights=correct) / np.bincount(person)
    return {
        "per_person": counts @ rates / counts.sum(1),
        "per_beat": Sample(counts, person).mean(correct),
    }


def compare(
    rows: dict[str, np.ndarray], person: np.ndarray, counts: np.ndarray, name: str
) -> dict:
    """同一批人上配对相减，正数表示按心搏分组更高。"""
    scores = {unit: accuracy(rows[f"{name}_{unit}"], person, counts) for unit in UNITS}
    return {
        key: {
            **{unit: float(scores[unit][key][0]) for unit in UNITS},
            "beat_minus_person": interval(scores["beat"][key] - scores["person"][key]),
        }
        for key in ("per_person", "per_beat")
    }


def distribution(values: np.ndarray) -> dict:
    """报告各次置换的均值和中间百分之九十五，不把它当作按人重抽的区间。"""
    return {
        "mean": float(values.mean()),
        "range95": np.quantile(values, [0.025, 0.975]).tolist(),
    }


def control(rows: dict[str, np.ndarray], person: np.ndarray) -> dict:
    """每次置换只跑一种分法，取二十个配对差的中间百分之九十五。"""

    def average(rows: np.ndarray) -> dict[str, np.ndarray]:
        """置换轮次分别计分，同一个人所有拍的权重之和为一。"""
        size = np.bincount(person)
        return {
            "per_person": np.array(
                [(np.bincount(person, weights=row) / size).mean() for row in rows]
            ),
            "per_beat": rows.mean(1),
        }

    rates = {unit: average(rows[f"extra_trees_{unit}"]) for unit in UNITS}
    differences = average(
        rows["extra_trees_beat"].astype(float) - rows["extra_trees_person"]
    )
    result = {}
    for key, values in differences.items():
        result[key] = {
            "differences": values.tolist(),
            **distribution(values),
            **{unit: distribution(scores[key]) for unit, scores in rates.items()},
        }
    return result


def split_unit(archive: Path, diagnosis: Path, root: Path, jobs: int) -> None:
    """从两份公开原件重算全部划分，只在本地保存逐拍结果。"""
    data = dataset(archive, diagnosis)
    beats = Beats.known(data)
    size = np.diff(data.long.offsets)
    exam = data.test & (data.labels.site >= 0)
    person = np.repeat(np.arange(exam.sum()), size[exam])
    counts = weights(int(exam.sum()))
    summary: dict = {
        "pilot": int((~data.test).sum()),
        "pilot_named": int((~beats.test).sum()),
        "pilot_beats": int((~beats.test[beats.person]).sum()),
        "patients": int(exam.sum()),
        "beats": len(person),
        "median_beats": float(np.median(size[exam])),
        "median_beats_all_named": float(np.median(size[data.labels.site >= 0])),
        "repeats": REPEATS,
        "folds": 5,
        "trees": 500,
        "permutations": PERMUTATIONS,
    }
    with ProcessPoolExecutor(jobs) as pool:
        for shuffled, n in [(False, REPEATS), (True, PERMUTATIONS)]:
            trials = list(
                pool.map(partial(evaluate, beats, shuffle=shuffled), range(n))
            )
            rows = {k: np.stack([trial[k] for trial in trials]) for k in trials[0]}
            save(
                root / ("shuffled.npz" if shuffled else "observed.npz"),
                person=person,
                **rows,
            )
            if shuffled:
                summary["shuffled"] = control(rows, person)
            else:
                summary["methods"] = {
                    name: compare(rows, person, counts, name) for name in METHODS
                }
                summary["logistic_iteration_limit"] = {
                    unit: int(rows[f"unconverged_{unit}"].sum()) for unit in UNITS
                }
            print(f"已完成{n}次{'打乱标签' if shuffled else '分折'}。", flush=True)
    write_json(Path("docs/research/split-unit.json"), summary)
