"""先核对五折存档，再生成各世界的波形、训练对照并汇总成绩。"""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from percuss.audit.controls import TRAINING, train_controls
from percuss.audit.exam import test_fold
from percuss.audit.scoring import summarize, world_scores
from percuss.audit.tables import tables
from percuss.audit.worlds import (
    WORLDS,
    audit_root,
    make_waves,
    naming,
    verify_zero,
)
from percuss.infer.folds import folds
from percuss.metrics.bootstrap import DRAWS
from percuss.run import write_json
from percuss.simulate.batch import PHYSICS_VERSION, collect


def audit(data: Path, runs: Path, jobs: int, timing: dict[str, float]) -> None:
    """组织十八个世界的考试。零改动通过后才允许生成、训练和比较。"""
    started = perf_counter()
    parts = folds(runs)
    root = audit_root(runs)
    cases = verify_zero(data, runs, parts, jobs)
    timing["zero"] = perf_counter() - started
    start = perf_counter()
    naming(data, runs, collect(root / "base", [c.index for c in cases]))
    make_waves(data, runs, cases, jobs)
    timing["generate"] = perf_counter() - start
    start = perf_counter()
    train_controls(runs, parts, jobs)
    timing["train"] = perf_counter() - start
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for task in as_completed(
            [pool.submit(test_fold, data, runs, f) for f in parts]
        ):
            task.result()
        tasks = [
            pool.submit(world_scores, runs, data, parts, name)
            for name in (*WORLDS, "pilot")
            if not (root / name / "statistics.npz").is_file()
        ]
        for task in as_completed(tasks):
            task.result()
    timing["predict_and_score"] = perf_counter() - start
    output = summarize(root)
    results = runs / "check"
    write_json(
        results / "audit.json",
        {
            "physics_version": PHYSICS_VERSION,
            "zero": json.loads((root / "zero.json").read_text()),
            "draws": DRAWS,
            "training": TRAINING,
            "worlds": output,
        },
    )
    rows = tables(output)
    (results / "audit-tables.md").write_text(rows)
    print(rows.split("## 左右")[0], flush=True)
    print(
        f"已按人给出六种训练、十八个世界和试验组的区间。完整表见 {results / 'audit-tables.md'}。"
    )
