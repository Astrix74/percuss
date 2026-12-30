"""从两份公开原件或五折模拟库临时出卷，核对 v2 汇总，不保留逐人答卷。"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from checks.published import compare
from percuss.bench.baselines import baseline
from percuss.bench.datasets import export
from percuss.bench.exchange import evaluate
from percuss.bench.tasks import CLASSES

ROOT = Path(__file__).resolve().parents[1]
NETWORKS = ("cnn", "cnn-calibrated")
METHODS = {
    "side": ("yoshida", "betensky", "he", "v2", *NETWORKS),
    "site11": NETWORKS,
    "site15": NETWORKS,
}


def reference() -> dict:
    """只接受对应原协议的完整汇总。"""
    ref = json.loads((ROOT / "docs/research/bench-v2.json").read_text())
    protocol = hashlib.sha256(
        (ROOT / "docs/specs/benchmark.md").read_bytes()
    ).hexdigest()
    if (
        ref["protocol"] != protocol
        or ref["dataset"] != "otva"
        or ref["analysis"] != "post-hoc"
        or {k: set(v) for k, v in ref["scores"].items()}
        != {k: set(v) for k, v in METHODS.items()}
    ):
        raise ValueError("v2 存档的协议、数据源或比较方法不符")
    return ref["scores"]


def verify(archive: Path, diagnosis: Path) -> None:
    """导出到临时目录，所有方法经正式的文件读写、校验和计分。"""
    expected = reference()
    for task, methods in METHODS.items():
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            out = base / "task"
            export(out, task, "otva", archive=archive, diagnosis=diagnosis)
            scores = {}
            for name in methods:
                answer = base / f"{name}.jsonl"
                baseline(out / "inputs.jsonl", answer, name)
                scores[name] = evaluate(out / "private/key.json", answer)["metrics"]
            count, errors = compare(expected[task], scores, tolerance=1e-6)
            if errors:
                raise ValueError(f"{task} 有 {len(errors)} 项不符，首项 {errors[0]}")
            print(f"{task} 共 {count} 项与事后汇总一致。", flush=True)


def simulation_reference() -> dict:
    """每折单独保留各任务的所有汇总，不能混用折间分块。"""
    ref = json.loads((ROOT / "docs/research/bench-v2-simulation.json").read_text())
    if (
        ref["protocol"]
        != hashlib.sha256((ROOT / "docs/specs/benchmark.md").read_bytes()).hexdigest()
        or ref["dataset"] != "simulation"
        or ref["model"] != "fold-cnn"
        or set(ref["scores"]) != set(CLASSES)
        or any(len(rows) != 5 for rows in ref["scores"].values())
    ):
        raise ValueError("模拟汇总缺少协议、模型、折或任务")
    return ref["scores"]


def verify_simulation(runs: Path) -> None:
    """检查随包小样，逐折用正式留出题和本折权重复算，预测程序不读取答案。"""
    from checks.bench_demo import demo
    from percuss.bench.datasets import DEMO

    expected = simulation_reference()
    with np.load(DEMO, allow_pickle=False) as saved:
        for key, value in demo(runs).items():
            if not np.array_equal(saved[key], value):
                raise ValueError(f"随包小样不符 {key}")
    for fold in range(5):
        for task in CLASSES:
            with TemporaryDirectory() as tmp:
                base = Path(tmp)
                out = base / "task"
                export(out, task, "simulation", runs=runs, fold=fold)
                answer = base / "predictions.jsonl"
                baseline(out / "inputs.jsonl", answer, "fold-cnn", runs=runs)
                scores = evaluate(out / "private/key.json", answer)["metrics"]
                count, errors = compare(expected[task][fold], scores, tolerance=1e-6)
                if errors:
                    raise ValueError(
                        f"第 {fold} 折 {task} 有 {len(errors)} 项不符，首项 {errors[0]}"
                    )
                print(f"第 {fold} 折 {task} 共 {count} 项与汇总一致。", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--diagnosis", type=Path)
    parser.add_argument("--simulation", type=Path, metavar="RUNS")
    args = parser.parse_args()
    if args.simulation is not None and args.archive is args.diagnosis is None:
        verify_simulation(args.simulation)
    elif (
        args.simulation is None
        and args.archive is not None
        and args.diagnosis is not None
    ):
        verify(args.archive, args.diagnosis)
    else:
        parser.error("请指定 --simulation RUNS 或同时指定 --archive 和 --diagnosis")
