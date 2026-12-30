"""从第零折提取每个分块首个模拟考试样本，不读真人，也不按模型结果选题。"""

from pathlib import Path

import numpy as np

from percuss.bench.datasets import DEMO, simulation
from percuss.run import save


def demo(runs: Path) -> dict[str, np.ndarray]:
    """保留实际出现的分块、本折参考坐标和按人重抽所需的组号。"""
    batch = simulation(runs, 0)
    _, indices = np.unique(batch["patch"], return_index=True)
    return {k: a if k == "centers" else a[indices] for k, a in batch.items()}


if __name__ == "__main__":
    save(DEMO, **demo(Path("runs")))
