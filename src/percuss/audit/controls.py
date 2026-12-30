"""沿用每折的训练名单和分块，训练不同误差档、仅早搏和单一身体的对照模型。"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from percuss.anatomy.sites import patches
from percuss.audit.worlds import audit_root
from percuss.infer.folds import Fold
from percuss.signal.prepare import paired_inputs
from percuss.simulate.batch import collect
from percuss.simulate.library import current_library, load_library

TRAINING = {"x0": 0, "x1": 1, "x2": 2, "x3": 3, "pvc": 2, "body": 2}


def weight_path(root: Path, part: Fold, method: str) -> Path:
    """只有 2 倍双心跳的正式模型从原目录读取。"""
    if method == "x2":
        return part.weight
    return root / "models" / method / f"{method}-fold-{part.number}.safetensors"


def fit_one(runs: Path, part: Fold, method: str) -> None:
    """按该折训练编号构造输入，单一身体也用该折原来的分块中心。"""
    from percuss.infer.network import train

    root = audit_root(runs)
    if method == "x2":
        raise ValueError("不得重训正式模型")
    path = weight_path(root, part, method)
    if path.exists():
        return
    tr = part.training
    if method == "body":
        body = collect(root / "one_body", tr)
        y = patches(body["position"], body["site"], part.centers)
        x = paired_inputs(body["ectopic"], body["sinus"])
    else:
        library = load_library(current_library(runs)[0])
        with np.load(part.folder / "atlas.npz", allow_pickle=False) as a:
            np.testing.assert_array_equal(a["train"], tr)
            np.testing.assert_array_equal(a["centers"], part.centers)
            y = a["labels"][tr]
        x = paired_inputs(library.ectopic[tr], library.sinus[tr])
        if method == "pvc":
            x[:, 8:] = 0
        del library
    train(x, y.ravel(), 100 + part.number, TRAINING[method], method != "pvc", path)


def train_controls(runs: Path, parts: list[Fold], jobs: int) -> None:
    """以每轮的断点续训五种对照，正式权重不交给训练函数。"""
    root = audit_root(runs)
    todo = [
        (part, k)
        for k in TRAINING
        if k != "x2"
        for part in parts
        if not weight_path(root, part, k).exists()
    ]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        work = [pool.submit(fit_one, runs, part, k) for part, k in todo]
        for n, task in enumerate(as_completed(work), 1):
            task.result()
            print(f"对照训练完成 {n}/{len(work)}。", flush=True)
