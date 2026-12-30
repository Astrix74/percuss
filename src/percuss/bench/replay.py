"""用已经训练好的六种内置模型给新的心跳预测，供重算真人成绩使用。"""

from pathlib import Path

import numpy as np

from percuss.audit.signals import seed_files
from percuss.bench import validate
from percuss.bench.exam import cnn_probabilities
from percuss.bench.frozen import artifact, trained_probabilities
from percuss.bench.models import ROUNDS, Neighbors
from percuss.infer.folds import training_directory
from percuss.signal.prepare import paired_inputs
from percuss.simulate.batch import PHYSICS_VERSION
from percuss.simulate.library import Library, library_directory, load_library


def library(runs: Path) -> Path:
    """按当前物理版本定位训练这些模型的案例库。"""
    return library_directory(runs, {"physics_version": PHYSICS_VERSION})


def paths(runs: Path, name: str, fold: int) -> list[Path]:
    """列出一种模型在一折里用到的文件，近邻模型只需要训练名单和分块。"""
    folder = training_directory(library(runs), 4500, True) / f"fold-{fold}"
    if name == "neighbors":
        return [folder / "atlas.npz"]
    if name in ROUNDS:
        return [artifact(runs / "bench" / name / f"fold-{fold}", name)]
    cnn = folder / f"fold-{fold}.safetensors"
    return [cnn, *seed_files(runs, fold).values()] if name == "ensemble" else [cnn]


def predict_fold(
    runs: Path, name: str, fold: int, x: np.ndarray, lib: Library | None = None
) -> np.ndarray:
    """只用本折的冻结文件重放，近邻的检索库可跨条件共享。"""
    files = paths(runs, name, fold)
    if name == "neighbors":
        if lib is None:
            raise ValueError("重放近邻缺少案例库")
        with np.load(files[0], allow_pickle=False) as atlas:
            people = atlas["train"]
            model = Neighbors()
            model.fit(
                paired_inputs(lib.ectopic[people], lib.sinus[people]),
                atlas["labels"][people].ravel(),
                fold,
            )
        prob = model.predict(x)
    elif name in ROUNDS:
        prob = trained_probabilities(name, files[0], x)
    elif name in ("cnn", "ensemble"):
        prob = cnn_probabilities(files, x)
    else:
        raise ValueError("没有此模型的重放方法")
    return validate(prob, len(x))


def predictions(runs: Path, name: str, x: np.ndarray) -> list[np.ndarray]:
    """同一批真人波形依次交给五折，保留独立答案。"""
    lib = load_library(library(runs)) if name == "neighbors" else None
    return [predict_fold(runs, name, fold, x, lib) for fold in range(5)]
