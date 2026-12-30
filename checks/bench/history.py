"""只读核对六模型的历史预测、成绩和可选的逐折权重重放。"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from checks.published import compare

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("cnn", "ensemble", "resnet", "transformer", "trees", "neighbors")


def reference() -> dict:
    """在重算前独立保存的事后快照，不使用运行目录内的成绩单作标准。"""
    result = json.loads((ROOT / "docs/research/bench-v1.json").read_text())
    if set(result) != set(MODELS):
        raise ValueError("历史模型集合有变动")
    return result


def check_card(name: str, result: dict, expected: dict) -> None:
    """预测摘要完全一致，评分仅允许浮点末位误差，忽略耗时。"""
    _, differences = compare(expected[name], result, tolerance=1e-12)
    if differences:
        raise ValueError(f"{name} 历史记录不一致，首项为 {differences[0]}")


def verify_models(runs: Path) -> None:
    """核对终考前冻结的清单、权重、分块和近邻使用的全部模拟病例。"""
    from percuss.bench.replay import library, paths
    from percuss.simulate.batch import PHYSICS_VERSION
    from percuss.simulate.library import BLOCK, block_path

    manifest = "study/bench-models.json"
    raw = (ROOT / manifest).read_bytes()
    frozen = json.loads((ROOT / "study/frozen.json").read_text())
    if hashlib.sha256(raw).hexdigest() != frozen["source_sha256"][manifest]:
        raise ValueError("六模型清单与原冻结记录不同")
    spec = json.loads(raw)
    source = library(runs)
    bank = [
        source / "manifest.json",
        *(block_path(source, i, BLOCK) for i in range(0, 4500, BLOCK)),
    ]
    models = {
        n: [
            [p.relative_to(runs).as_posix() for p in paths(runs, n, i)]
            for i in range(5)
        ]
        for n in MODELS
    }
    extra = [p.relative_to(runs).as_posix() for p in bank]
    required = {
        s for groups in models.values() for group in groups for s in group
    } | set(extra)
    if (
        spec["physics_version"] != PHYSICS_VERSION
        or spec["models"] != models
        or set(spec["neighbors_library"]) != set(extra)
        or set(spec["sha256"]) != required
    ):
        raise ValueError("模型路径、顺序或案例库版本与原清单不同")
    for path, digest in spec["sha256"].items():
        with (runs / path).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"冻结文件不一致 {path}")
    print(f"冻结文件核对通过，共 {len(required)} 个。", flush=True)


def history(data: Path, runs: Path, replay: bool) -> None:
    """重算每个指标。完整模式逐折重新预测，四种改名条件共享原答案。"""
    import torch

    from percuss.audit.exam import test_inputs
    from percuss.audit.worlds import ANGLES, audit_root
    from percuss.bench.exam import EXAMS, pilot_data
    from percuss.bench.replay import library, predict_fold
    from percuss.bench.runner import fingerprint
    from percuss.bench.scoring import score
    from percuss.infer.folds import folds
    from percuss.simulate.library import load_library

    torch.set_num_threads(1)
    expected = reference()
    verify_models(runs)
    parts = folds(runs)
    pilot = pilot_data(data, runs)
    with TemporaryDirectory() as tmp:
        for name in MODELS:
            folder = runs / "bench" / name
            signature = fingerprint(runs, parts, name)
            if signature != expected[name]["sha256"]:
                raise ValueError(f"{name} 预测摘要与本轮重构前不同")
            if replay:
                bank = load_library(library(runs)) if name == "neighbors" else None
                for f in parts:
                    base = None
                    for world in EXAMS:
                        if world in ANGLES:
                            predicted = base
                        else:
                            x = test_inputs(audit_root(runs), world, f, pilot)
                            predicted = predict_fold(runs, name, f.number, x, bank)
                            if world == "base":
                                base = predicted
                        with np.load(
                            folder / f"fold-{f.number}" / f"{world}.npz",
                            allow_pickle=False,
                        ) as saved:
                            p = saved["probability"]
                        if (
                            predicted is None
                            or predicted.shape != p.shape
                            or predicted.dtype != p.dtype
                            or predicted.tobytes() != p.tobytes()
                        ):
                            raise ValueError(
                                f"{name} 第 {f.number} 折 {world} 重放不同"
                            )
                    print(f"{name} 第 {f.number} 折逐位一致。", flush=True)
            result = score(data, runs, parts, folder, comparison_dir=Path(tmp))
            check_card(name, {**result, "sha256": signature}, expected)
            print(f"{name} 预测摘要和重算成绩一致。", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--replay", action="store_true", help="额外从权重重放全部折和条件"
    )
    args = parser.parse_args()
    history(args.data, args.runs, args.replay)
