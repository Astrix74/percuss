"""按预定的随包流程在全部双拍记录上选方法、训练并核对保存的模型。"""

import json
from pathlib import Path

import numpy as np
import torch

from checks.origin_models import OPTIONS, SEEDS, methods
from checks.origin_selection import PACKAGE, choose
from checks.origin_transfer import additional, prepare_features
from percuss.learn.data import Dataset, Waves
from percuss.learn.final import Ensemble, fit_all, full_fold
from percuss.learn.records import dataset
from percuss.learn.validation import Neural
from percuss.run import write_json


def eligible(summary: dict) -> bool:
    """损失差必须为负，且配对区间整体低于零。"""
    loss = summary["minus_linear"]["package"]["loss"]
    return loss["estimate"] < 0 and loss["ci95"][1] < 0


def replay(folder: Path, inputs: dict[str, Waves]) -> np.ndarray:
    """按清单重载各方法，平均各自已校准的联合概率。"""
    meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    return np.mean(
        [
            Ensemble.read(folder / name).predict(inputs[name])
            for name in meta["methods"]
        ],
        axis=0,
    )


def fit_package(data: Dataset, features: Path, out: Path) -> None:
    """五折挑选只用检验组的内折预测。确定组合后再在全部人上训练。"""
    fold = full_fold(data.test)
    y = data.labels.take(fold.train)
    candidates = {**methods(data), **additional(data, features)}
    candidates["relative"] = Neural(data.long.relative(), OPTIONS, SEEDS)
    validation = {}
    tuned = {}
    for name in PACKAGE:
        method = candidates[name]
        if isinstance(method, Neural):
            validation[name], setting, temps = method.tune(fold, y)
            tuned[name] = (method, setting, temps)
        else:
            validation[name] = method.fit(fold, y).validation

    pair, winner = choose(validation, y.take(fold.validation), PACKAGE)
    selected = pair if winner == "candidate6" else (winner,)
    print("全体记录选中", selected, flush=True)
    if any(name not in tuned for name in selected):
        raise ValueError("选中的组合包含回归方法，不能按小网络格式保存。")
    inputs = {}
    predictions = []
    for name in selected:
        method, setting, temps = tuned[name]
        result = fit_all(method, fold, y, setting, temps)
        inputs[name] = method.waves
        predictions.append(result.predict(method.waves))
        result.save(out / name)
    write_json(
        out / "model.json",
        {
            "fold_seed": fold.seed,
            "patients": len(fold.train),
            "winner": winner,
            "methods": selected,
            "side_cut": 0.5,
            "coverage": 0.8,
        },
    )
    if not np.array_equal(np.mean(predictions, axis=0), replay(out, inputs)):
        raise ValueError("保存前后的组合概率不一致。")


def final(archive: Path, diagnosis: Path, root: Path) -> None:
    """先检查随包流程的区间，符合事先写定的规则才运行全体训练。"""
    summary = json.loads(
        Path("docs/research/origin-network.json").read_text(encoding="utf-8")
    )
    if not eligible(summary):
        print("随包流程未达到训练条件。")
        return
    torch.set_num_threads(1)
    data = dataset(archive, diagnosis)
    fit_package(data, prepare_features(archive, root, data), root / "final")
