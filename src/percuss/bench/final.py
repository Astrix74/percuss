"""主评分完成后，独占一次机会，用已核对的模型给同一批心跳评分。"""

import json
import re
from pathlib import Path

import numpy as np
import torch

from percuss.anatomy.sites import DETAILED
from percuss.audit.signals import seed_files
from percuss.bench import validate
from percuss.bench.exam import cnn_probabilities
from percuss.bench.frozen import artifact, trained_probabilities
from percuss.bench.models import ROUNDS, Neighbors
from percuss.bench.runner import BUILTIN
from percuss.bench.scoring import human_scores
from percuss.infer.folds import inputs, training_directory
from percuss.metrics.bootstrap import interval
from percuss.simulate.batch import PHYSICS_VERSION
from percuss.simulate.library import BLOCK, block_path, library_directory, load_library
from percuss.study.files import load, read_only, seal, sha, stamp

MANIFEST = Path("study/bench-models.json")
RESULT = Path("study/bench-results.json")


def locked_directory() -> Path:
    """命令行不能改锁定目录，测试在这里替换成临时目录。"""
    return Path.home() / ".local/share/percuss-locked"


def library(runs: Path) -> Path:
    """按冻结的物理版本定位终考模型对应的案例库。"""
    return library_directory(runs, {"physics_version": PHYSICS_VERSION})


def paths(runs: Path, name: str, fold: int) -> list[Path]:
    """清单和实际推断共用这一份路径规则，不从文件中导入任意模型。"""
    folder = training_directory(library(runs), 4500, True) / f"fold-{fold}"
    if name == "neighbors":
        return [folder / "atlas.npz"]
    if name in ROUNDS:
        return [artifact(runs / "bench" / name / f"fold-{fold}", name)]
    cnn = folder / f"fold-{fold}.safetensors"
    return [cnn, *seed_files(runs, fold).values()] if name == "ensemble" else [cnn]


def manifest(runs: Path, order: np.ndarray) -> dict:
    """近邻用原始模拟训练块和分块表，不另存训练库。文件只记相对路径。"""
    root = library(runs)
    shared = [
        root / "manifest.json",
        *[block_path(root, i, BLOCK) for i in range(0, 4500, BLOCK)],
    ]
    checks = {}

    def register(files: list[Path]) -> list[str]:
        """记录相对路径和文件摘要，重复使用的权重只校验一次。"""
        keys = []
        for path in files:
            key = path.relative_to(runs).as_posix()
            if key not in checks:
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"模型文件缺失或是链接，{key}")
                checks[key] = sha(path)
            keys.append(key)
        return keys

    return {
        "physics_version": PHYSICS_VERSION,
        "pilot_site_order": order.tolist(),
        "models": {
            name: [register(paths(runs, name, i)) for i in range(5)] for name in BUILTIN
        },
        "neighbors_library": register(shared),
        "sha256": checks,
    }


def predictions(runs: Path, name: str, x: np.ndarray) -> list[np.ndarray]:
    """只加载既有权重。近邻按各折原训练名单取出早搏和对应分块。"""
    lib = load_library(library(runs)) if name == "neighbors" else None
    output = []
    for fold in range(5):
        files = paths(runs, name, fold)
        if lib is not None:
            with np.load(files[0], allow_pickle=False) as atlas:
                people = atlas["train"]
                model = Neighbors()
                model.fit(
                    inputs(lib.ectopic[people], lib.sinus[people]),
                    atlas["labels"][people].ravel(),
                    fold,
                )
            prob = model.predict(x)
        elif name in ROUNDS:
            prob = trained_probabilities(name, files[0], x)
        else:
            prob = cnn_probabilities(files, x)
        output.append(validate(prob, len(x)))
    return output


def read_inputs(
    history: Path, checks: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """只在独占标记写入后核对并读取主评分留下的两个只读文件。"""
    beats = history / "beats.npz"
    labels = history / "labels.npz"
    for path in (beats, labels):
        read_only(path, checks[path.name])
    data, truth = load(beats), load(labels)
    x, pvc, sinus = data["x"], data["has_pvc"], data["has_sinus"]
    site, left = truth["site"], truth["left"]
    if (
        x.shape != (250, 16, 40)
        or any(a.shape != (250,) for a in (pvc, sinus, site, left))
        or any(a.dtype != np.bool_ for a in (pvc, sinus, left))
        or not np.isin(site, np.arange(-1, 13)).all()
    ):
        raise ValueError("主评分心跳或标签格式不符")
    keep = pvc & sinus
    if not np.isfinite(x[keep]).all() or not np.isin(site[keep], DETAILED).any():
        raise ValueError("心跳包含非有限值或没有能评细分部位的病人")
    return x[keep], site[keep], left[keep], keep


def run_exam(runs: Path) -> None:
    """检查完成凭据和模型在前，独占开考在后。此后即使失败也不自动重试。"""
    locked = locked_directory()
    history = locked / "study"
    completed = history / "completed.json"
    if not completed.is_file():
        raise ValueError("主评分尚未完成，禁止打开终考心跳和标签")
    if locked.is_symlink() or history.is_symlink():
        raise ValueError("锁定目录不能是链接")
    read_only(completed)
    output = locked / "bench"
    if output.exists() or RESULT.exists():
        raise ValueError("六模型终考评分已经开始，不能重开")
    checks = json.loads(completed.read_text()).get("sha256", {})
    if not isinstance(checks, dict) or not all(
        re.fullmatch(r"[0-9a-f]{64}", str(checks.get(key)))
        for key in ("beats.npz", "labels.npz")
    ):
        raise ValueError("主评分完成记录缺少有效校验值")
    frozen = json.loads(MANIFEST.read_text())
    order = np.asarray(frozen.get("pilot_site_order", []))
    if not np.array_equal(np.sort(order), DETAILED) or manifest(runs, order) != frozen:
        raise ValueError("六模型清单或模型文件校验失败")

    torch.set_num_threads(1)
    output.mkdir(mode=0o700)
    stamp(
        output / "started.json",
        models_sha256=sha(MANIFEST),
        completed_sha256=sha(completed),
    )
    x, site, left, keep = read_inputs(history, checks)
    scores = {}
    hashes = {}
    for name in BUILTIN:
        p = predictions(runs, name, x)
        hashes[name] = seal(
            output / f"{name}.npz",
            {"included": keep, "probability": np.stack(p, axis=1)},
            arrays=True,
        )
        rows = human_scores(site, left, p, order, compare_size=True)
        row = {key: interval(value) for key, value in rows.items()}
        scores[name] = {
            "metrics": row,
            "recognizes_sites": row["cover_minus_same_size"]["ci95"][0] > 0,
        }
    summary = {
        "patients": len(site),
        "detailed_patients": int(np.isin(site, DETAILED).sum()),
        "universal_failure": all(
            s["metrics"]["site_cover"]["ci95"][1] < 0.80 for s in scores.values()
        ),
        "models": scores,
    }
    digest = seal(RESULT, summary)
    stamp(output / "completed.json", sha256=hashes, summary_sha256=digest)
    print("六模型评分完成，汇总见 study/bench-results.json。")
