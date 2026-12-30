"""复核虚拟病人的价值，另写一套求解，并用多组随机初值重复网络对照。

运行 uv run python -m checks value-recheck 写入 runs/check/patient-recheck.json。
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from checks.patients.groups import real_groups
from checks.patients.value import (
    ARMS,
    DRAWS,
    REPEATS,
    Arm,
    Group,
    bounds,
    learn,
    repeat,
)
from checks.published import check, rounded
from percuss.learn.features import embedding, packaged, untrained

PUBLISHED = Path("docs/research/patient-value-recheck.json")
WAVE = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, None)
SCORE = (1.0, 10.0, 100.0, None)
INITIAL = 5
SIZES = {"side": (12, 25, 50, 100), "site": (50, 100)}
# 考题、做法、真人数量和抽样次数，合计 75 组。
SAMPLES = (
    ("side", "real", 12, 20),
    ("side", "virtual", 12, 20),
    ("side", "untrained", 12, 20),
    ("side", "real", 50, 5),
    ("side", "untrained", 50, 5),
    ("site", "both", 50, 5),
)


def second(
    y: np.ndarray,
    s: np.ndarray | None,
    x: np.ndarray | None,
    classes: int,
    test: tuple[np.ndarray | None, np.ndarray | None, int],
) -> np.ndarray:
    """用自动求导在未降维的波形上求解。调用方传入已处理好的训练和考试输入，返回对数概率。"""
    counts = np.bincount(y, minlength=classes) + 1.0
    offset = torch.tensor(np.log(counts / counts.sum()))
    if s is None and x is None:
        # 两种信息都关闭时直接使用常见程度，不再学截距。
        return np.tile(offset.numpy(), (test[2], 1))
    target, rows = torch.tensor(y), torch.arange(len(y))
    trust = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    shift = torch.zeros(classes, dtype=torch.float64, requires_grad=True)
    unknown = [shift]
    scores = gram = dual = None
    if s is not None:
        scores = torch.tensor(s)
        unknown.append(trust)
    if x is not None:
        # 波形权重是训练波形的线性组合，未知数是每位训练者的系数。
        gram = torch.tensor(x @ x.T)
        dual = torch.zeros((len(y), classes), dtype=torch.float64, requires_grad=True)
        unknown.append(dual)
    solver = torch.optim.LBFGS(
        unknown,
        max_iter=400,
        tolerance_grad=1e-7,
        tolerance_change=1e-12,
        history_size=20,
        line_search_fn="strong_wolfe",
    )

    def loss() -> torch.Tensor:
        """按方案写出目标，梯度交给自动求导。"""
        solver.zero_grad()
        logits = (offset + shift).expand(len(y), classes)
        value = 0.5 * (shift @ shift)
        if scores is not None:
            logits = logits + trust * scores
            value = value + 0.5 * (trust**2).sum()
        if gram is not None and dual is not None:
            logits = logits + gram @ dual
            value = value + 0.5 * (dual * (gram @ dual)).sum()
        value = value - torch.log_softmax(logits, 1)[rows, target].sum()
        value.backward()
        return value

    solver.step(loss)
    if s is not None and float(trust.detach()) < 0:
        # 目标是凸的，不受限的最优系数为负时，受限的最优系数就是零。
        return second(y, np.zeros_like(s), x, classes, test)
    s2, x2, n = test
    logits = np.tile((offset + shift).detach().numpy(), (n, 1))
    if s2 is not None:
        logits = logits + float(trust.detach()) * s2
    if x is not None and x2 is not None and dual is not None:
        logits = logits + x2 @ (x.T @ dual.detach().numpy())
    return torch.log_softmax(torch.tensor(logits), 1).numpy()


def relearn(group: Group, arm: Arm, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """重写选惩罚的过程，返回每位考试者的损失。惩罚通过缩放输入实现，未知数的惩罚都是一。"""
    s = None if arm.score is None else group.scores[arm.score]
    x = None if arm.feature is None else group.features[arm.feature]

    def one(
        a: np.ndarray, b: np.ndarray, trust: float | None, ridge: float | None
    ) -> np.ndarray:
        """用 a 组求解，给出 b 组的损失。"""
        sa = sb = xa = xb = None
        if s is not None and trust is not None:
            size = np.sqrt((s[a] ** 2).mean()) * np.sqrt(trust)
            sa, sb = s[a] / size, s[b] / size
        if x is not None and ridge is not None:
            mean, scale = x[a].mean(0), x[a].std(0)
            scale = np.where(scale < 1e-9, 1.0, scale) * np.sqrt(ridge)
            xa, xb = (x[a] - mean) / scale, (x[b] - mean) / scale
        p = second(group.y[a], sa, xa, group.classes, (sb, xb, len(b)))
        return -p[np.arange(len(b)), group.y[b]]

    # 矩阵很小，多线程只会互相等待。
    torch.set_num_threads(1)
    parts = np.array_split(np.arange(len(train)), 5)

    def inner(trust: float | None, ridge: float | None) -> float:
        """训练者内部五折的总损失。"""
        return sum(
            float(one(np.delete(train, q), train[q], trust, ridge).sum()) for q in parts
        )

    trust = None if s is None else min(SCORE, key=lambda v: inner(v, None))
    ridge = None if x is None else min(WAVE, key=lambda v: inner(trust, v))
    return one(train, test, trust, ridge)


def same(job: tuple[Group, str, int, int]) -> float:
    """两套程序使用相同的学习者和考试者，返回单人损失的最大差。"""
    group, name, n, seed = job
    rng = np.random.default_rng(900 + seed)
    people = np.flatnonzero(group.test)
    test = people[rng.permutation(len(people))[: len(people) // 5]]
    train = rng.permutation(np.setdiff1d(np.arange(len(group.y)), test))[:n]
    arm = ARMS.get(name, Arm(feature=name))
    first = -learn(group, arm, train, test)[np.arange(len(test)), group.y[test]]
    return float(np.abs(first - relearn(group, arm, train, test)).max())


def networks(
    groups: dict[str, Group], x: np.ndarray, jobs: int
) -> dict[str, list[dict]]:
    """看过主结果后补做。五组随机初值各自计分，再与虚拟病人训练的网络按人配对。"""
    names = [f"untrained-{i}" for i in range(INITIAL)]
    features = {n: embedding(untrained(i), x) for i, n in enumerate(names)}
    features["trained"] = embedding(packaged(), x)
    arms = {n: Arm(feature=n) for n in ("trained", *names)}
    result = {}
    for task, group in groups.items():
        rows = {k: v if task == "side" else v[group.rows] for k, v in features.items()}
        bank = Group(group.y, group.test, group.scores, rows, group.rows)
        tasks = [(bank, arms, SIZES[task], i) for i in range(REPEATS)]
        with ProcessPoolExecutor(jobs) as pool:
            loss = np.mean([r[0] for r in pool.map(repeat, tasks)], axis=0)
        people = loss.shape[2]
        rng = np.random.default_rng(20261230)
        weight = rng.multinomial(people, np.full(people, 1 / people), DRAWS) / people
        table = []
        for i, n in enumerate(SIZES[task]):
            gap = loss[i, 0] - loss[i, 1:].mean(0)
            table.append(
                {
                    "n": n,
                    "trained": float(loss[i, 0].mean()),
                    "untrained": loss[i, 1:].mean(1).tolist(),
                    "trained_minus_untrained": float(gap.mean()),
                    "ci": bounds(weight @ gap),
                }
            )
        result[task] = table
    return result


def recheck(archive: Path, diagnosis: Path, out: Path, jobs: int) -> bool:
    """重算两项复核并与公布的汇总比较。"""
    groups = real_groups(archive, diagnosis)
    tasks = [
        (groups[task], name, n, seed)
        for task, name, n, times in SAMPLES
        for seed in range(times)
    ]
    with ProcessPoolExecutor(jobs) as pool:
        worst = max(pool.map(same, tasks))
    print(f"两套求解比较 {len(tasks)} 组，单人损失最多相差 {worst:.1e}", flush=True)
    side = groups["side"]
    x = side.features["wave"].reshape(len(side.y), 16, 40).astype(np.float32)
    computed = rounded({"solver_gap": worst, "networks": networks(groups, x, jobs)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(computed, ensure_ascii=False, indent=2) + "\n")
    if worst > 1e-3:
        return False
    if not PUBLISHED.exists():
        print("还没有公布的复核汇总。")
        return True
    return check("网络对照", json.loads(PUBLISHED.read_text()), computed)
