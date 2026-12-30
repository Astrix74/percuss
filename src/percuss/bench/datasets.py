"""主办方从随包示例、正式模拟留出折或公开原件生成任务。"""

from pathlib import Path

import numpy as np

from percuss.anatomy.sites import DETAILED, NAMES, PATCH_LEFT, PATCH_SITE
from percuss.bench.exchange import export_files
from percuss.bench.tasks import CLASSES, DATASETS, PROTOCOL

DEMO = Path(__file__).with_name("demo.npz")


def verify_geometry(
    patch: np.ndarray, position: np.ndarray, centers: np.ndarray
) -> None:
    """拦截负下标、非整数标签和无效空间坐标。"""
    if (
        patch.ndim != 1
        or patch.dtype.kind not in "iu"
        or np.any((patch < 0) | (patch >= 48))
        or centers.shape != (48, 3)
        or position.shape != (len(patch), 3)
        or not np.isfinite(centers).all()
        or not np.isfinite(position).all()
    ):
        raise ValueError("分块标签或参考坐标无效")


def simulation(runs: Path, fold: int) -> dict[str, np.ndarray]:
    """只读本折考试者。按五折的原有输入与分块顺序验证波形和答案。"""
    from percuss.infer.folds import exam_inputs, folds
    from percuss.signal.prepare import paired_inputs
    from percuss.simulate.library import current_library, load_library

    part = folds(runs)[fold]
    bank = load_library(current_library(runs)[0])
    with np.load(part.folder / "exam.npz", allow_pickle=False) as z:
        patch = z["labels"]
        position = z["position"]
    verify_geometry(patch, position, part.centers)
    with np.load(part.folder / "atlas.npz", allow_pickle=False) as atlas:
        if not (
            np.array_equal(atlas["centers"], part.centers)
            and np.array_equal(atlas["train"], part.training)
            and np.array_equal(atlas["labels"][part.exam].ravel(), patch)
            and np.array_equal(atlas["position"][part.exam].reshape(-1, 3), position)
        ):
            raise ValueError("本折分块或位置与训练图谱不一致")
    if len(patch) != 4000 or not np.array_equal(
        PATCH_SITE[patch], bank.site[part.exam].ravel()
    ):
        raise ValueError("模拟库和本折存档的部位顺序不一致")
    waves = paired_inputs(bank.ectopic[part.exam], bank.sinus[part.exam])
    return {
        "x": exam_inputs(waves, fold, True),
        "patch": patch,
        "position": position,
        "centers": part.centers,
        "group": np.repeat(np.arange(len(part.exam)), 40),
    }


def export(
    out: Path,
    task: str,
    dataset: str = "demo",
    *,
    runs: Path = Path("runs"),
    fold: int | None = None,
    archive: Path | None = None,
    diagnosis: Path | None = None,
) -> int:
    """按任务固定分母，真人只允许在明确给出两份原件时读取。"""
    if task not in CLASSES or dataset not in DATASETS:
        raise ValueError("未知任务或数据集")
    if out.exists():
        raise ValueError("请选择新的试卷目录")
    if dataset != "simulation" and fold is not None:
        raise ValueError("只有 simulation 需要 --fold")
    detail = task in ("site11", "site15")
    classes = CLASSES[task]
    m = {
        "protocol": PROTOCOL,
        "dataset": dataset,
        "fold": fold,
        "task": task,
        "classes": list(classes),
    }
    if dataset == "otva":
        if task == "patch48" or archive is None or diagnosis is None:
            raise ValueError(
                "otva 没有分块真值，并且需要同时提供 --archive 和 --diagnosis"
            )
        from percuss.study.records import people

        rows = people(archive, diagnosis)
        mask = rows["has_pvc"] & rows["has_sinus"]
        counts = (
            len(mask),
            int(mask.sum()),
            int(rows["left"][mask].sum()),
            int(np.isin(rows["site"][mask], DETAILED).sum()),
        )
        if counts != (250, 234, 52, 202):
            raise ValueError("公开数据分组与协议不符")
        pool = counts[0]
        x, left, site = (rows[k][mask] for k in ("x", "left", "site"))
        groups = np.arange(len(x))
    else:
        if archive is not None or diagnosis is not None:
            raise ValueError("只有 otva 接收真人原件")
        if dataset == "demo":
            with np.load(DEMO, allow_pickle=False) as z:
                rows = dict(z)
            verify_geometry(rows["patch"], rows["position"], rows["centers"])
        else:
            if type(fold) is not int or fold not in range(5):
                raise ValueError("simulation 请明确提供 --fold 0 至 4")
            rows = simulation(runs, fold)
        x, patch, groups = rows["x"], rows["patch"], rows["group"]
        site, left = PATCH_SITE[patch], PATCH_LEFT[patch]
        pool = len(x)
    if task == "patch48":
        m["centers"] = rows["centers"].tolist()
    idx = np.flatnonzero(np.isin(site, DETAILED)) if detail else np.arange(len(x))
    truth = []
    for i in idx:
        if task == "patch48":
            row = {
                "label": str(rows["patch"][i]),
                "position": rows["position"][i].tolist(),
            }
        else:
            row = {
                "label": NAMES[site[i]] if detail else ("left" if left[i] else "right")
            }
        row["group"] = int(groups[i])
        truth.append(row)
    m["size"] = len(idx)
    export_files(
        out, m, x[idx], truth, {"pool": pool, "paired": len(x), "eligible": len(idx)}
    )
    return len(idx)
