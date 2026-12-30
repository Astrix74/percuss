"""在固定公开队列和双重留出解剖上重建同一权重的首轮概率与损失。"""

import hashlib
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

from checks import transfer as tr
from checks.bench.external_sites import diagnostics
from checks.published import compare
from checks.transfer_lock import RAW, save
from percuss.anatomy.sites import DETAILED, PATCH_SITE
from percuss.bench.datasets import simulation
from percuss.infer.folds import folds
from percuss.infer.network import BATCH, EPOCHS, network, probabilities
from percuss.run import save as save_arrays
from percuss.signal.prepare import paired_inputs
from percuss.simulate.library import Library, assignments, current_library, load_library
from percuss.study.records import cohorts

SUPPORT = [26, 5, 3, 14, 3, 20, 52, 18, 20, 24, 17]
DEVELOPMENT = [8, 2, 2, 4, 1, 6, 18, 6, 7, 7, 7]
RUNS = Path("runs")


def require(condition: object, message: str) -> None:
    """遇到工程验收失败时终止，不靠可被关闭的 assert。"""
    if not condition:
        raise ValueError(message)


def array_hash(a: np.ndarray) -> str:
    """仅保存整批摘要，不发布逐条波形或个体哈希。"""
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()


def clinical_rows() -> dict[str, np.ndarray]:
    """核对公开原件和固定划分，输出无编号、按原数值编号升序的合格记录。"""
    pilot, exam = cohorts(RAW / "PVCVTRawECGData.zip", RAW / "Diagnosis.xlsx")
    require(not set(pilot["ids"]) & set(exam["ids"]), "公开分组重叠")
    result = {}
    for key, rows, counts, support in [
        ("dev", pilot, (84, 80, 68), DEVELOPMENT),
        ("test", exam, (250, 234, 202), SUPPORT),
    ]:
        both = rows["has_pvc"] & rows["has_sinus"]
        used = both & np.isin(rows["site"], DETAILED)
        require((len(used), both.sum(), used.sum()) == counts, "分组或选拍计数变化")
        x = rows["x"][used]
        y = np.searchsorted(DETAILED, rows["site"][used])
        require(x.shape == (len(y), 16, 40) and np.isfinite(x).all(), "双拍输入无效")
        require(np.bincount(y).tolist() == support, "部位人数变化")
        require(np.array_equal(y < 5, rows["left"][used]), "部位与侧别不符")
        result[key + "_x"] = x
        result[key + "_y"] = y
    return result


def fold_data(bank: Library, fold: int) -> dict[str, np.ndarray]:
    """用原版双重解剖留出名单，验证实际库与名单、坐标和试题顺序。"""
    part = folds(RUNS)[fold]
    cases = assignments(4500)
    require(np.array_equal(bank.heart, [a.heart for a in cases]), "库与心脏名单不符")
    require(np.array_equal(bank.torso, [a.torso for a in cases]), "库与躯干名单不符")
    idx = part.training[(part.training < 520) & (bank.torso[part.training] != 0)]
    require(len(idx) == 320, "训练组合数不符")
    anatomy = []
    for a, nt, ne in [(bank.heart, 16, 4), (bank.torso, 20, 5)]:
        train, test = np.unique(a[idx]), np.unique(a[part.exam])
        require(
            len(train) == nt and len(test) == ne and not set(train) & set(test),
            "解剖交叉",
        )
        anatomy.append(a[part.exam])
    require(len(set(zip(bank.heart[idx], bank.torso[idx]))) == 320, "训练组合重复")
    cols = (2 * DETAILED[:, None] + np.arange(2)).ravel()
    site = bank.site[idx][:, cols]
    require(np.all(site == np.repeat(DETAILED, 2)), "训练部位不符")
    train_x = paired_inputs(bank.ectopic[idx][:, cols], bank.sinus[idx])
    train_y = np.searchsorted(DETAILED, site.ravel())
    require(
        train_x.shape == (7040, 16, 40) and np.isfinite(train_x).all(), "训练输入不符"
    )
    rows = simulation(RUNS, fold)
    mask = np.isin(PATCH_SITE[rows["patch"]], DETAILED)
    x = rows["x"][mask]
    y = np.searchsorted(DETAILED, PATCH_SITE[rows["patch"]][mask])
    case = rows["group"][mask]
    heart, torso = anatomy
    h = np.unique(heart, return_inverse=True)[1]
    t = np.unique(torso, return_inverse=True)[1]
    cell = 5 * h + t
    require(np.array_equal(np.bincount(cell), np.repeat(5, 20)), "解剖组合重复次数不符")
    require(np.array_equal(case, np.repeat(np.arange(100), 22)), "同人心跳未成组")
    require(
        np.array_equal(y, np.tile(np.repeat(np.arange(11), 2), 100)), "留出部位不符"
    )
    require(x.shape == (2200, 16, 40) and np.isfinite(x).all(), "留出波形无效")
    return {
        "train_x": train_x,
        "train_y": train_y,
        "train_idx": idx,
        "sim_x": x,
        "sim_y": y,
        "case": case,
        "heart": h,
        "torso": t,
        "cell": cell,
        "exam_idx": part.exam,
    }


def zero_normal(x: np.ndarray) -> np.ndarray:
    """仅保留早搏，后八个通道固定为零。"""
    return np.concatenate([x, np.zeros_like(x)], axis=1)


def fit_single(
    x: np.ndarray, y: np.ndarray, seed: int
) -> tuple[nn.Module, list[float]]:
    """复用原网络和单周期训练设置，额外保留每轮训练损失与模型状态。"""
    torch.manual_seed(seed)
    model = network()
    model[-1] = nn.Linear(192, 11)
    return fit_epochs(model, zero_normal(x), y, seed)


def fit_epochs(
    model: nn.Module, x: np.ndarray, y: np.ndarray, seed: int
) -> tuple[nn.Module, list[float]]:
    """按固定训练量拟合，不向优化器提供考试信息。"""
    require(np.array_equal(np.unique(y), np.arange(11)), "训练须覆盖十一类")
    require(x.shape == (len(y), 16, 40) and np.isfinite(x).all(), "训练双通路维度不符")
    tx = torch.as_tensor(x, dtype=torch.float32)
    ty = torch.as_tensor(y, dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.004, total_steps=EPOCHS * math.ceil(len(x) / BATCH)
    )
    curve = []
    for epoch in range(EPOCHS):
        torch.manual_seed(seed + 10000 * (epoch + 1))
        total = 0.0
        for batch in torch.randperm(len(y)).split(BATCH):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(tx[batch]), ty[batch])
            require(torch.isfinite(loss), "训练损失无效")
            total += loss.item() * len(batch)
            loss.backward()
            opt.step()
            schedule.step()
        curve.append(total / len(y))
    return model.eval(), curve


def predict_shuffled(
    predict: Callable[[np.ndarray], np.ndarray], x: np.ndarray, seed: int
) -> np.ndarray:
    """模型只接收乱序波形，外部按逆置换恢复顺序。"""
    order = np.random.default_rng(seed).permutation(len(x))
    p = tr.normalize(predict(x[order]))
    require(len(p) == len(x), "缺少预测")
    return p[np.argsort(order)]


def verify_old(given: dict, computed: dict) -> int:
    """用历史预设容差逐项核对，人数与标志必须精确。"""
    count, mismatches = compare(given, computed, tolerance=1e-6)
    if mismatches:
        raise ValueError(f"旧成绩复现失败 {mismatches[:4]}")
    return count


def controls(y: np.ndarray, z: np.ndarray, prior: np.ndarray, ref: np.ndarray) -> dict:
    """对照模型只看训练频率，正值表示 CNN 损失较低。"""
    freq = tr.losses(y, np.tile(prior, (len(y), 1)))
    return dict(
        zip(tr.COMPONENTS, (ref @ tr.class_means(y, freq - z)).tolist(), strict=True)
    )


def deletions(s: dict, c: np.ndarray, m: np.ndarray, y: np.ndarray) -> dict:
    """留一心脏或躯干敏感性，不能当作独立解剖抽样的置信区间。"""
    out = {}
    w = np.bincount(y) / len(y)
    for key in ("heart", "torso"):
        rows = []
        for j in np.unique(s[key]):
            keep = s[key][s["case"]] != j
            gap = c.mean(0) - w @ tr.class_means(s["sim_y"][keep], m[keep])
            g = c[:, 0].mean() - m[keep, 0].mean()
            rows.append(
                {
                    "omitted": int(j),
                    "raw_gap": float(g),
                    "gaps": gap.tolist(),
                    "dominance": float(2 * gap[2] - g),
                }
            )
        out[key] = rows
    return out


def run(folder: Path, private: Path) -> None:
    """同一冻结实例答两份试卷，先通过历史复现再计算新分解。"""
    torch.set_num_threads(1)
    truth = json.loads((folder / "truth.json").read_text())
    require(truth["regular_pass"], "合成统计验收未通过，先定位失效范围")
    archived = json.loads(Path("docs/research/external-sites.json").read_text())[
        "scores"
    ]
    s = fold_data(load_library(current_library(RUNS)[0]), 0)
    print("Training one model on 7040 simulated PVCs.", flush=True)
    start = monotonic()
    model, curve = fit_single(s["train_x"][:, :8], s["train_y"], 10)
    elapsed = monotonic() - start
    save_file(model.state_dict(), str(private / "cnn.safetensors"))
    print("Training complete. Reading the public copies.", flush=True)
    r = clinical_rows()
    y, ys = r["test_y"], s["sim_y"]
    audit = {
        "train_seconds": elapsed,
        "training_cross_entropy": curve,
        "parameters": sum(a.numel() for a in model.parameters()),
        "clinical_x_sha256": array_hash(r["test_x"][:, :8].astype("<f4")),
        "clinical_y_sha256": array_hash(y.astype("u1")),
        "seed": 10,
        "fold": 0,
        "clinical_flow": [[84, 80, 68], [250, 234, 202]],
        "train_n": len(s["train_y"]),
        "ht_cells": np.bincount(s["cell"]).tolist(),
    }
    save(folder / "audit.json", audit)

    def predict(waves: np.ndarray) -> np.ndarray:
        """仅使用早搏通道。"""
        return probabilities(model, zero_normal(waves))

    metrics, predictions, replay = {}, {}, {}
    for i, (name, x, labels) in enumerate(
        [("simulation", s["sim_x"], ys), ("otva", r["test_x"], y)]
    ):
        p = predict_shuffled(predict, x[:, :8], 991 + i)
        predictions[name] = p
        score = tr.score_metrics(labels, p)
        metrics[name] = score
        old = archived[name]["simulation-single-cnn"]
        replay[name] = verify_old(old["metrics"], score["v2"]) + verify_old(
            old["diagnostics"], diagnostics(labels, p)
        )
    print("Archived aggregate replay passed.", replay, flush=True)
    save_arrays(private / "clinical.npz", **r)
    save_arrays(
        private / "answers.npz",
        **predictions,
        sim_y=ys,
        **{k: s[k] for k in ("case", "cell", "heart", "torso")},
    )
    prior = (np.bincount(r["dev_y"]) + 1) / (len(r["dev_y"]) + 11)
    c = tr.losses(y, predictions["otva"])
    m = tr.losses(ys, predictions["simulation"])
    parts = tr.decomposition(y, c, ys, m, s["case"], s["cell"], prior, resample=True)
    raw_c = tr.estimate(c / len(y), y, tr.COMPONENTS)
    raw_m = tr.estimate(tr.collapse(m / len(ys), s["case"]), s["cell"], tr.COMPONENTS)
    raw_gap = tr.estimate(
        np.vstack([c / len(y), -tr.collapse(m / len(ys), s["case"])]),
        np.r_[y, s["cell"] + 11],
        tr.COMPONENTS,
    )
    gains = {}
    for ref, w in tr.reference_weights(y, prior).items():
        gains[ref] = {
            name: {
                label: controls(b, z, freq, w)
                for label, b, z in (("clinical", y, c), ("simulation", ys, m))
            }
            for name, freq in (("simulation", np.ones(11) / 11), ("development", prior))
        }
    save(
        folder / "results.json",
        {
            "metrics": metrics,
            "historical_checks": replay,
            "raw": {"clinical": raw_c, "simulation": raw_m, "gap": raw_gap},
            "standardized": parts,
            "frequency_minus_model": gains,
            "class_means": {
                "clinical": tr.class_means(y, c).tolist(),
                "simulation": tr.class_means(ys, m).tolist(),
            },
            "deletion": deletions(s, c, m, y),
        },
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
