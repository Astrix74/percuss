"""用同一套计分与噪声比较两版模型，区分题目变化和模型变化。"""

from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from percuss.infer.library import Library
from percuss.infer.network import network, probabilities
from percuss.infer.training import exam_inputs, training_directory
from percuss.physics.simulation import PHYSICS_VERSION, collect

PREVIOUS = "endocardium-v2"


def simulation(
    probability: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    position: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """用最高概率块中心计算毫米误差，逐例统计累计八成的最小集合是否命中。"""
    order = np.argsort(-probability, axis=1, kind="stable")
    distance = np.linalg.norm(centers[order[:, 0]] - position, axis=1)
    cumulative = np.cumsum(np.take_along_axis(probability, order, axis=1), axis=1)
    sizes = (cumulative < 0.8).sum(axis=1) + 1
    rank = (order == labels[:, None]).argmax(axis=1)
    return distance, rank < sizes


def summarize(distance: np.ndarray, covered: np.ndarray) -> dict[str, float]:
    """分折、全体和独立第二十颗 CT 用同一口径汇总。"""
    return {
        "median_mm": float(np.median(distance)),
        "coverage": float(np.mean(covered)),
        "patients": len(distance) // 40,
    }


def compare_fold(
    previous: Path, current: Path, fold: int
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """核对两版考试逐例配对，四次前向预测中同版的两次必须复现原预测。"""
    paths = [base / f"fold-{fold}" for base in (previous, current)]
    results = {}
    with (
        np.load(paths[0] / "exam.npz", allow_pickle=False) as old,
        np.load(paths[1] / "exam.npz", allow_pickle=False) as new,
    ):
        if (
            str(old["physics_version"]) != PREVIOUS
            or str(new["physics_version"]) != PHYSICS_VERSION
        ):
            raise ValueError("互考的模型版本与协议不一致")
        for key in (
            "training",
            "exam",
            "heart",
            "torso",
            "centers",
            "labels",
            "position",
        ):
            if not np.array_equal(old[key], new[key]):
                raise ValueError(f"第 {fold} 折的 {key} 不能逐例配对")
        ids = new["exam"].tolist()
        batches = [collect(root.parent / "people", ids) for root in (previous, current)]
        for key in ("source", "position", "site", "heart", "torso"):
            if not np.array_equal(batches[0][key], batches[1][key]):
                raise ValueError(f"第 {fold} 折案例库的 {key} 不一致")
        names = ("old", "new")
        for row, archive in enumerate((old, new)):
            model = network()
            model.load_state_dict(
                load_file(str(paths[row] / f"fold-{fold}.safetensors"))
            )
            model.eval()
            use_sinus = bool(archive["use_sinus"])
            for col, batch in enumerate(batches):
                cases = Library(
                    **{key: batch[key] for key in Library.__dataclass_fields__}
                )
                x = exam_inputs(cases.inputs(use_sinus), fold, use_sinus)
                probability = probabilities(model, x)
                if row == col and not np.array_equal(
                    probability, archive["probability"]
                ):
                    raise ValueError(
                        f"第 {fold} 折的 {names[row]} 模型未复现自身考试预测"
                    )
                results[f"{names[row]}_on_{names[col]}"] = simulation(
                    probability, new["labels"], new["centers"], new["position"]
                )
    return results


def cross_exam(directory: Path, size: int) -> dict | None:
    """本地有内膜传导版模型时自动互考，每格合并全部早搏后再取中位数。"""
    prior_root = directory.parent.parent / f"library-{PREVIOUS}-base"
    previous = training_directory(prior_root, size, True)
    if size != 4500 or not previous.exists():
        return None
    folds = [compare_fold(previous, directory, i) for i in range(5)]
    results = {}
    for key in folds[0]:
        distances, covered = zip(*(row[key] for row in folds))
        results[key] = summarize(np.concatenate(distances), np.concatenate(covered))
    return results


def print_cross_exam(results: dict | None) -> None:
    """每格并列误差中位数和八成范围覆盖率，缺少内膜传导版模型时明确标出。"""
    if results is None:
        print("本地没有配套的两版 4500 人模型，未做互考。")
        return
    print(
        "两版模型互考，每格为误差中位数和八成范围覆盖率。朝向和速度同时改变，不能分开归因。"
    )
    print(f"| 模型 | {PREVIOUS} 试题 | {PHYSICS_VERSION} 试题 |")
    print("|---|---:|---:|")
    for key, name in (("old", PREVIOUS), ("new", PHYSICS_VERSION)):
        cells = []
        for column in ("old", "new"):
            item = results[f"{key}_on_{column}"]
            cells.append(f"{item['median_mm']:.4f} mm，{item['coverage']:.3%}")
        print(f"| {name} | {cells[0]} | {cells[1]} |")
