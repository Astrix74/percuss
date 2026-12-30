"""为报警和调温准备额外种子，在各折上计算六项报警信号。"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from percuss.anatomy.sites import DETAILED
from percuss.audit.exam import wave_batch
from percuss.audit.temperature import Observations
from percuss.audit.worlds import (
    ANGLES,
    WORLDS,
    audit_root,
    require_identical,
    verify_zero,
)
from percuss.data.pilot import read_pilot
from percuss.infer.folds import Fold, exam_inputs, folds, pilot_inputs
from percuss.metrics.classification import detailed, left_score, side
from percuss.run import save
from percuss.signal.prepare import paired_inputs, unit
from percuss.simulate.library import current_library, load_library

if TYPE_CHECKING:
    from torch.nn import Module


def seed_files(runs: Path, fold: int) -> dict[int, Path]:
    """每折四个新种子单独存放，不把原权重交给训练函数。"""
    root = audit_root(runs) / "alarm" / "seeds"
    return {
        i: root / f"fold-{fold}-seed-{i}.safetensors"
        for i in range(200 + 10 * fold, 204 + 10 * fold)
    }


def train_fold(runs: Path, part: Fold) -> None:
    """沿用原折训练人群、分块和十轮双心跳训练设置。"""
    from percuss.infer.network import train

    paths = seed_files(runs, part.number)
    if all(p.is_file() for p in paths.values()):
        return
    tr = part.training
    with np.load(part.folder / "atlas.npz", allow_pickle=False) as a:
        np.testing.assert_array_equal(a["train"], tr)
        np.testing.assert_array_equal(a["centers"], part.centers)
        y = a["labels"][tr].ravel()
    library = load_library(current_library(runs)[0])
    x = paired_inputs(library.ectopic[tr], library.sinus[tr])
    del library
    for seed, path in paths.items():
        train(x, y, seed, 2, True, path)


def prepare(data: Path, runs: Path, jobs: int) -> list[Fold]:
    """先复核原始概率，再按折并行，折内顺序训练四个种子。"""
    parts = folds(runs)
    verify_zero(data, runs, parts, jobs)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(train_fold, runs, p) for p in parts]
        for task in tasks:
            task.result()
    return parts


SIGNALS = (
    "entropy",
    "disagreement",
    "pvc_distance",
    "sinus_distance",
    "neighbors",
    "instability",
)


def entropy(p: np.ndarray) -> np.ndarray:
    """用部位分布的熵衡量不确定性，供报警和分歧计算使用。"""
    return -(p * np.log(p + 1e-12)).sum(-1)


def disagreement(p: np.ndarray) -> np.ndarray:
    """五个种子各自先归一到十一部位，再计算平均分布的熵减平均熵。"""
    return entropy(p.mean(0)) - entropy(p).mean(0)


def neighbor_signal(
    x: np.ndarray, bank: np.ndarray, labels: np.ndarray, p: np.ndarray
) -> np.ndarray:
    """分批穷举本折训练库中的细分部位，比较相关最高的 64 拍与网络的总变差距离。"""
    import torch

    b = torch.from_numpy(bank)
    q = torch.from_numpy(unit(x[:, :8]))
    nearest = torch.cat([(v @ b.T).topk(64, 1).indices for v in q.split(128)]).numpy()
    counts = np.stack([np.bincount(labels[t], minlength=11) for t in nearest])
    return np.abs(counts / 64 - p).sum(1) / 2


def unstable(model: "Module", x: np.ndarray, p: np.ndarray, fold: int) -> np.ndarray:
    """原模型固定，同一折的不同世界用相同的 32 组一倍模拟误差。"""
    import torch

    from percuss.infer.network import BUMPS, probabilities

    g = torch.Generator().manual_seed(fold)
    values = torch.from_numpy(x.astype(np.float32))
    change = np.zeros(len(x))
    for _ in range(32):
        mix = torch.eye(8) + 0.2 * torch.randn(len(x), 8, 8, generator=g)
        mixed = torch.cat((mix @ values[:, :8], mix @ values[:, 8:]), 1)
        augmented = mixed + 0.3 * (torch.randn(len(x), 16, 9, generator=g) @ BUMPS)
        q = detailed(probabilities(model, augmented.numpy()))
        change += np.abs(q - p).sum(1) / 2
    return change / 32


def signals_fold(data: Path, runs: Path, part: Fold) -> None:
    """预测沿用原模型，四个新模型仅进分歧。命名世界复用零改动信号。"""
    import torch
    from safetensors.torch import load_file

    from percuss.infer.network import network, probabilities

    torch.set_num_threads(1)
    root = audit_root(runs)
    f = part.number
    models = []
    for weight in (part.weight, *seed_files(runs, f).values()):
        model = network()
        model.load_state_dict(load_file(str(weight)))
        models.append(model.eval())
    lib = load_library(current_library(runs)[0])
    sites = lib.site[part.training].ravel()
    known = np.isin(sites, DETAILED)
    bank = unit(lib.ectopic[part.training])[known]
    labels = np.searchsorted(DETAILED, sites[known])
    del lib
    pilot = read_pilot(data, runs)
    for name in (*WORLDS, "pilot"):
        if name in ANGLES:
            continue
        dest = root / "alarm" / name / f"fold-{f}.npz"
        if dest.exists():
            continue
        if name == "pilot":
            x = pilot_inputs(pilot, True)
            site, left = pilot.site, pilot.left
        else:
            waves = wave_batch(root, name, part)
            x = exam_inputs(paired_inputs(waves["ectopic"], waves["sinus"]), f, True)
            site = waves["site"].ravel()
            left = side(site)
        with np.load(root / name / f"fold-{f}.npz", allow_pickle=False) as previous:
            raw = previous["x2"]
            require_identical(probabilities(models[0], x), raw, f)
            p = detailed(raw)
            pvc = 1 - previous["near"]
            sinus = 1 - previous["sinus"]
            if name != "pilot":
                sinus = np.repeat(sinus, 40)
        stack = np.stack([p, *[detailed(probabilities(m, x)) for m in models[1:]]])
        signals = np.column_stack(
            [
                entropy(p),
                disagreement(stack),
                pvc,
                sinus,
                neighbor_signal(x, bank, labels, p),
                unstable(models[0], x, p, f),
            ]
        )
        if not np.isfinite(signals).all():
            raise ValueError("报警信号中出现非有限值")
        save(
            dest,
            p=p,
            signals=signals,
            site=site,
            left=left,
            predicted_left=left_score(raw),
            fold=np.full(len(p), f),
        )
        print(f"第 {f} 折 {name} 的六种信号已计算。", flush=True)


def observations(root: Path, name: str, parts: list[Fold]) -> Observations:
    """为命名世界换回对应的真值，其他世界直接合并各折，不平均概率。"""
    rows = []
    for part in parts:
        source = "base" if name in ANGLES else name
        with np.load(
            root / "alarm" / source / f"fold-{part.number}.npz", allow_pickle=False
        ) as z:
            row = dict(z)
        if name in ANGLES:
            row["site"] = wave_batch(root, name, part)["site"].ravel()
        rows.append(row)
    return Observations(**{k: np.concatenate([r[k] for r in rows]) for k in rows[0]})
