"""按心脏和躯干划分训练与考试病人，供各考场复用输入和单折预测。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from percuss.data.pilot import Pilot
from percuss.simulate.batch import PHYSICS_VERSION
from percuss.simulate.library import assignments, current_library


@dataclass(frozen=True)
class Fold:
    """保留原考试顺序和分块中心，六种训练都沿用同一组编号。"""

    number: int
    folder: Path
    training: np.ndarray
    exam: np.ndarray
    centers: np.ndarray

    @property
    def weight(self) -> Path:
        """给出正式 2 倍单折权重，检查时始终以只读方式载入。"""
        return self.folder / f"fold-{self.number}.safetensors"


def training_directory(root: Path, size: int, use_sinus: bool) -> Path:
    """两种主模型各自保存选档、权重和考试结果，共用同一份物理波形。"""
    mode = "paired" if use_sinus else "pvc"
    return root / f"train-{size}-{mode}"


def pilot_inputs(pilot: Pilot, use_sinus: bool) -> np.ndarray:
    """缺失的正常心跳已经在读取时补零，只看早搏时清空整个后八路。"""
    return np.concatenate(
        (pilot.ectopic, pilot.sinus if use_sinus else np.zeros_like(pilot.sinus)),
        axis=1,
    )


def split_cases(
    hearts: np.ndarray, torsos: np.ndarray, fold: int
) -> tuple[np.ndarray, np.ndarray]:
    """只用两种解剖都没见过的人考试，只有一种被留出的人不进本折。"""
    held_heart = np.isin(hearts, [f"ct{i:02}" for i in range(1, 21) if i % 5 == fold])
    held_torso = (torsos != 0) & (torsos % 5 == fold)
    train = np.flatnonzero(~held_heart & ~held_torso)
    test = np.flatnonzero(held_heart & held_torso)[:100]
    if len(test) != 100:
        raise ValueError("案例不足以组成每折一百人的考试")
    return train, test


def folds(runs: Path) -> list[Fold]:
    """从训练结果读取五折名单，并按原解剖分组规则独立检查。"""
    library, settings = current_library(runs)
    if settings["patients"] != 4500 or not settings["use_sinus"]:
        raise ValueError("五折结果须用 4500 位虚拟病人，并输入早搏和正常心跳")
    source = training_directory(library, 4500, True)
    cases = assignments(4500)
    hearts = np.array([c.heart for c in cases])
    torsos = np.array([c.torso for c in cases])
    partitions = []
    for f in range(5):
        path = source / f"fold-{f}"
        train, exam = split_cases(hearts, torsos, f)
        with np.load(path / "exam.npz", allow_pickle=False) as z:
            if (
                str(z["physics_version"]) != PHYSICS_VERSION
                or not z["use_sinus"]
                or z["strength"] != 2
            ):
                raise ValueError(f"第 {f} 折版本、输入或误差档不符")
            for name, expected in (
                ("training", train),
                ("exam", exam),
                ("heart", hearts[exam]),
                ("torso", torsos[exam]),
            ):
                np.testing.assert_array_equal(z[name], expected, err_msg=name)
            partitions.append(Fold(f, path, train, exam, z["centers"]))
    return partitions


def inputs(ectopic: np.ndarray, sinus: np.ndarray) -> np.ndarray:
    """每人的正常心跳只存一次，考试时再与其四十次早搏配对。"""
    return np.concatenate(
        (ectopic, np.broadcast_to(sinus[:, None], ectopic.shape)), axis=2
    ).reshape(-1, 16, 40)


def exam_inputs(beats: np.ndarray, fold: int, use_sinus: bool) -> np.ndarray:
    """让本轮考试和两版互考共用同一份逐折噪声，禁用正常心跳时将后八路清零。"""
    rows = beats.reshape(-1, 16, 40)
    noise = np.random.default_rng([1, fold]).normal(0, 0.12, rows.shape)
    inputs = rows + noise.astype(np.float32)
    if not use_sinus:
        inputs[:, 8:] = 0
    return inputs


def predict(weight: Path, x: np.ndarray) -> np.ndarray:
    """按原考试批量对单个模型做前向计算，不加载真人校准。"""
    import torch
    from safetensors.torch import load_file

    from percuss.infer.network import network, probabilities

    torch.set_num_threads(1)
    model = network()
    model.load_state_dict(load_file(str(weight)))
    return probabilities(model.eval(), x)
