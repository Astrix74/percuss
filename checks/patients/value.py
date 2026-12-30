"""回答一批虚拟病人顶得上多少位真人，规则见 docs/research/patient-value-plan.md。"""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeResult, minimize
from scipy.special import log_softmax
from sklearn.model_selection import KFold, StratifiedKFold

REPEATS = 20
FOLDS = 5
DRAWS = 2000
PRIMARY = 50
TRUST = (1.0, 10.0, 100.0, np.inf)
PENALTIES = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, np.inf)
SITE_SIZES = (12, 25, 50, 100)
SIDE_SIZES = (12, 25, 50, 100, 200)


@dataclass(frozen=True)
class Group:
    """一道考题的全部病人。scores 和 features 按名称存放不同来源，行号与病人一致。

    rows 是这些病人在全部双拍真人中的行号，补做对照时用来取同一批人。
    """

    y: np.ndarray
    test: np.ndarray
    scores: dict[str, np.ndarray]
    features: dict[str, np.ndarray]
    rows: np.ndarray | None = None

    @property
    def classes(self) -> int:
        """部位个数，由网络答案的列数决定，不受某类缺人影响。"""
        return next(iter(self.scores.values())).shape[1]


@dataclass(frozen=True)
class Arm:
    """一种做法打开哪一份网络答案、哪一份波形，None 表示关闭。"""

    score: str | None = None
    feature: str | None = None


ARMS = {
    "frequency": Arm(),
    "real": Arm(feature="wave"),
    "virtual": Arm(score="virtual"),
    "both": Arm(score="virtual", feature="wave"),
    "shuffled": Arm(score="shuffled", feature="wave"),
}


@dataclass(frozen=True)
class Basis:
    """把波形标准化后换到训练样本张成的空间，结果相同而未知数更少。"""

    mean: np.ndarray
    scale: np.ndarray
    axes: np.ndarray

    @classmethod
    def of(cls, x: np.ndarray) -> "Basis":
        """只用训练者的波形求均值、幅度和方向。"""
        mean, scale = x.mean(0), x.std(0)
        scale = np.where(scale < 1e-9, 1.0, scale)
        _, size, axes = np.linalg.svd((x - mean) / scale, full_matrices=False)
        return cls(mean, scale, axes[size > 1e-9 * max(size[0], 1e-300)])

    def apply(self, x: np.ndarray) -> np.ndarray:
        """用训练者的均值和幅度处理任意病人。"""
        return (x - self.mean) / self.scale @ self.axes.T


def frequency(y: np.ndarray, classes: int) -> np.ndarray:
    """人数加一后的对数比例，没抽到的部位也有合理的小概率。"""
    counts = np.bincount(y, minlength=classes) + 1
    return np.log(counts / counts.sum())


def fit(
    y: np.ndarray,
    offset: np.ndarray,
    s: np.ndarray | None,
    z: np.ndarray | None,
    penalty: float,
    trust: float = 1.0,
) -> tuple[float, np.ndarray, np.ndarray | None]:
    """最小化带惩罚的损失，返回网络系数、截距和波形权重。惩罚为无穷大时关闭对应的一项。"""
    n, k = len(y), len(offset)
    if s is not None and not np.isfinite(trust):
        s = None
    if z is not None and not np.isfinite(penalty):
        z = None
    if s is None and z is None:
        return 0.0, np.zeros(k), None
    truth = np.eye(k)[y]
    rows = np.zeros((n, k)) if s is None else s
    # 按各方向的大小缩放未知数，只加快收敛，不改变最优解。
    hold = trust if s is not None else 1.0
    step = None if z is None else 1 / np.sqrt((z**2).sum(0) / k + penalty)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        """同时给出目标值和梯度。"""
        h, b = theta[0], theta[1 : k + 1]
        logits = offset + b + h * rows
        w = None
        if z is not None and step is not None:
            w = theta[k + 1 :].reshape(-1, k) * step[:, None]
            logits = logits + z @ w
        logp = log_softmax(logits, axis=1)
        value = -logp[np.arange(n), y].sum() + 0.5 * (hold * h * h + b @ b)
        error = np.exp(logp) - truth
        grad = [np.array([(error * rows).sum() + hold * h]), error.sum(0) + b]
        if z is not None and step is not None and w is not None:
            value += 0.5 * penalty * (w**2).sum()
            grad.append(((z.T @ error + penalty * w) * step[:, None]).ravel())
        return float(value), np.concatenate(grad)

    size = 1 + k + (0 if z is None else z.shape[1] * k)
    bounds = [(0.0, None)] + [(None, None)] * (size - 1)
    result = minimize(
        objective,
        np.zeros(size),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-6},
    )
    if not isinstance(result, OptimizeResult) or not np.isfinite(result.fun):
        raise ArithmeticError("拟合没有得到有限结果")
    if result.nit >= 2000:
        raise ArithmeticError("拟合没有收敛")
    theta = result.x
    w = None if step is None else theta[k + 1 :].reshape(-1, k) * step[:, None]
    return float(theta[0]), theta[1 : k + 1], w


def predict(
    offset: np.ndarray,
    fitted: tuple[float, np.ndarray, np.ndarray | None],
    s: np.ndarray | None,
    z: np.ndarray | None,
    n: int,
) -> np.ndarray:
    """返回每个人在各部位上的对数概率。"""
    h, b, w = fitted
    logits = np.tile(offset + b, (n, 1))
    if s is not None:
        logits = logits + h * s
    if z is not None and w is not None:
        logits = logits + z @ w
    return log_softmax(logits, axis=1)


def learn(group: Group, arm: Arm, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """只看训练者的标签，在他们内部先选网络答案的惩罚，再选波形的惩罚，然后给考试者打分。"""
    y, k = group.y, group.classes
    s = None if arm.score is None else group.scores[arm.score]
    x = None if arm.feature is None else group.features[arm.feature]

    def run(
        a: np.ndarray, b: np.ndarray, options: list[tuple[float, float]], wave: bool
    ) -> list[np.ndarray]:
        """用 a 组学习、给 b 组打分，依次试各组惩罚。尺度和方向都只由 a 组决定。"""
        offset = frequency(y[a], k)
        sa = sb = za = zb = None
        if s is not None:
            size = max(float(np.sqrt((s[a] ** 2).mean())), 1e-9)
            sa, sb = s[a] / size, s[b] / size
        if x is not None and wave:
            basis = Basis.of(x[a])
            za, zb = basis.apply(x[a]), basis.apply(x[b])
        return [
            predict(offset, fit(y[a], offset, sa, za, penalty, trust), sb, zb, len(b))
            for trust, penalty in options
        ]

    def choose(options: list[tuple[float, float]], wave: bool) -> tuple[float, float]:
        """按内部五折的总损失挑选，并列时取靠后的更强惩罚。"""
        total = np.zeros(len(options))
        # train 的次序已经随机，不再打乱，所有做法使用相同的内部分组。
        for a, b in KFold(min(FOLDS, len(train))).split(train):
            truth = y[train[b]]
            answers = run(train[a], train[b], options, wave)
            total += [-p[np.arange(len(truth)), truth].sum() for p in answers]
        return options[len(total) - 1 - int(total[::-1].argmin())]

    trust = np.inf
    if s is not None:
        trust, _ = choose([(t, np.inf) for t in TRUST], False)
    penalty = np.inf
    if x is not None:
        _, penalty = choose([(trust, p) for p in PENALTIES], True)
    return run(train, test, [(trust, penalty)], x is not None)[0]


def shuffled(group: Group, rng: np.random.Generator) -> Group:
    """把网络答案整行换给别人，学习者和考试者各自打乱，保留答案的分布。"""
    order = np.arange(len(group.y))
    for part in (group.test, ~group.test):
        index = np.flatnonzero(part)
        order[index] = rng.permutation(index)
    scores = {**group.scores, "shuffled": group.scores["virtual"][order]}
    return replace(group, scores=scores)


def repeat(
    job: tuple[Group, dict[str, Arm], tuple[int, ...], int],
) -> tuple[np.ndarray, np.ndarray]:
    """重复一次五折，返回每种人数、每种做法下每位考试者的损失和首选是否命中。"""
    group, arms, sizes, seed = job
    rng = np.random.default_rng([20261230, seed])
    group = shuffled(group, rng)
    people = np.flatnonzero(group.test)
    others = np.flatnonzero(~group.test)
    loss = np.full((len(sizes) + 1, len(arms), len(people)), np.nan)
    hit = np.zeros_like(loss)
    split = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
    for train, test in split.split(people, group.y[people]):
        pool = rng.permutation(np.concatenate((others, people[train])))
        truth = group.y[people[test]]
        for i, n in enumerate((*sizes, len(pool))):
            for j, arm in enumerate(arms.values()):
                p = learn(group, arm, pool[:n], people[test])
                loss[i, j, test] = -p[np.arange(len(test)), truth]
                hit[i, j, test] = p.argmax(1) == truth
    if not np.isfinite(loss).all():
        raise ArithmeticError("有人没有得到成绩")
    return loss, hit


def equivalent(sizes: np.ndarray, curve: np.ndarray, target: float) -> float:
    """只用真人需要多少人才能达到目标损失。比所有人数都好记正无穷，比最少人数还差记零。"""
    # 真人增加不该使成绩变差，抽样波动造成的回升按之前最好的成绩处理。
    best = np.minimum.accumulate(curve)
    if target < best[-1]:
        return np.inf
    if target > best[0]:
        return 0.0
    i = int(np.argmax(best <= target))
    if i == 0:
        return float(sizes[0])
    share = (best[i - 1] - target) / (best[i - 1] - best[i])
    a, b = np.log(sizes[i - 1]), np.log(sizes[i])
    return float(np.exp(a + share * (b - a)))


def bounds(values: np.ndarray) -> list[float]:
    """两端各去掉 2.5%。含无穷大时取实际出现的值，不在有限值和无穷大之间插值。"""
    low, high = np.quantile(values, [0.025, 0.975], method="closest_observation")
    return [float(low), float(high)]


def label(value: float, grid: np.ndarray) -> float | str:
    """超出曲线两端时写成大于或小于，不外推。"""
    if np.isinf(value):
        return f">{grid[-1]:.0f}"
    return f"<{grid[0]:.0f}" if value == 0 else value


def summarize(
    loss: np.ndarray,
    hit: np.ndarray,
    arms: dict[str, Arm],
    sizes: tuple[int, ...],
    pool: float,
) -> dict:
    """按人汇总。loss 的维度依次是人数、做法、病人，已对重复取平均。"""
    people = loss.shape[2]
    names = list(arms)
    grid = np.array([*sizes, pool], dtype=float)
    rng = np.random.default_rng(20261230)
    weight = rng.multinomial(people, np.full(people, 1 / people), DRAWS) / people
    mean, drawn = loss.mean(2), np.einsum("ijp,dp->dij", loss, weight)
    real = names.index("real")
    base = names.index("frequency")
    at = list(grid).index(PRIMARY)
    table = []
    for i, n in enumerate(grid):
        row = {"n": float(n), "arms": {}}
        for j, name in enumerate(names):
            row["arms"][name] = {
                "loss": float(mean[i, j]),
                "hits": float(hit[i, j].sum()),
                "over_frequency": float(mean[i, base] - mean[i, j]),
                "over_frequency_ci": bounds(drawn[:, i, base] - drawn[:, i, j]),
                "over_real": float(mean[i, real] - mean[i, j]),
                "over_real_ci": bounds(drawn[:, i, real] - drawn[:, i, j]),
            }
        table.append(row)
    worth = {}
    for name in names:
        if name in ("frequency", "real"):
            continue
        j = names.index(name)
        points = {}
        for i, n in enumerate(grid):
            value = equivalent(grid, mean[:, real], mean[i, j])
            draws = np.array(
                [equivalent(grid, d[:, real], d[i, j]) for d in drawn], dtype=float
            )
            points[f"{n:.0f}"] = {
                "patients": label(value, grid),
                "ci": [label(v, grid) for v in bounds(draws)],
            }
        worth[name] = points
    both = names.index("both")
    low, high = bounds(drawn[:, at, real] - drawn[:, at, both])
    gain = float(mean[at, real] - mean[at, both])
    doubling = float(mean[at, real] - mean[at + 1, real])
    return {
        "people": people,
        "curve": table,
        "equivalent": worth,
        "primary": {
            "n": PRIMARY,
            "gain": gain,
            "ci": [low, high],
            "gain_of_50_more_real": doubling,
            "helps": low > 0,
            "below_50_more_real": high < doubling,
        },
    }


def measure(
    group: Group, arms: dict[str, Arm], sizes: tuple[int, ...], jobs: int
) -> dict:
    """并行重复后先对每个人取平均，再交给汇总。"""
    tasks = [(group, arms, sizes, i) for i in range(REPEATS)]
    if jobs == 1:
        rows = [repeat(t) for t in tasks]
    else:
        with ProcessPoolExecutor(jobs) as workers:
            rows = list(workers.map(repeat, tasks))
    loss = np.mean([r[0] for r in rows], axis=0)
    hit = np.mean([r[1] for r in rows], axis=0)
    pool = len(group.y) - group.test.sum() / FOLDS
    return summarize(loss, hit, arms, sizes, float(pool))


def save(path: Path, value: dict) -> None:
    """只保存汇总，不写逐人数值。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
