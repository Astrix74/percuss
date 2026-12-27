"""把中间结果原子写入运行目录，记录每次计算的环境和耗时。"""

import json
import os
import platform
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, time_ns

import numpy as np


def save(path: Path, **arrays: np.ndarray) -> None:
    """写完一个完整的数值块才让续跑任务看到它。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez(f, allow_pickle=False, **arrays)
    tmp.replace(path)


def write_json(path: Path, value: object) -> None:
    """原子保存阶段结果或运行记录，不接受非有限数。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


@contextmanager
def record(runs: Path, name: str, **settings: object) -> Iterator[dict[str, float]]:
    """为命令保留可重现的配置、版本和各步耗时，即使检查失败也记录。"""
    start = perf_counter()
    timings: dict[str, float] = {}
    model = platform.machine()
    if sys.platform == "darwin":
        model = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
    try:
        yield timings
    finally:
        timings["total"] = perf_counter() - start
        write_json(
            runs / "logs" / f"{name}-{time_ns()}.json",
            {
                "command": sys.argv,
                "settings": settings,
                "seconds": timings,
                "model": model,
                "platform": platform.platform(),
                "python": platform.python_version(),
                "packages": {
                    pkg: version(pkg)
                    for pkg in ("numpy", "scipy", "torch", "scikit-learn", "percuss")
                },
            },
        )
