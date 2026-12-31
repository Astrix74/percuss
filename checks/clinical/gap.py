"""比较真人和虚拟病人的部位差别，查明细分部位为什么认不出来。只输出汇总，不写逐人数值。

运行 uv run python -m checks gap 写入 runs/check/gap.json。
"""

import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from checks.published import NUMBERS, check, rounded
from percuss.anatomy.sites import DETAILED, NAMES
from percuss.simulate.library import Library, current_library, load_library
from percuss.study.records import Arrays, cohorts

LEFT, RIGHT = DETAILED[DETAILED < 6], DETAILED[DETAILED >= 6]
# 每组对比由相对的两类部位组成，后五组都在同一侧内部。
SEPTAL = ("LC", "RC", "AnteriorSeptal", "PosteriorSeptal")
CONTRASTS = {
    "左侧对右侧": (tuple(NAMES[i] for i in LEFT), tuple(NAMES[i] for i in RIGHT)),
    "右室外壁和前窦对间隔侧": (("AC", "FreeWall"), SEPTAL),
    "左窦和前间隔对右窦和后间隔": (
        ("LC", "AnteriorSeptal"),
        ("RC", "PosteriorSeptal"),
    ),
    "左右窦对瓣下前后间隔": (("LC", "RC"), ("AnteriorSeptal", "PosteriorSeptal")),
    "前窦对游离壁": (("AC",), ("FreeWall",)),
    "左冠窦对主动脉二尖瓣连接": (("LCC",), ("AMC",)),
}
NOISE = 0.12  # 与虚拟病人考试相同的测量噪声，单位是归一后的幅度。
PENALTIES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)


def real(archive: Path, diagnosis: Path) -> Arrays:
    """合并试验组和检验组，保留两种心跳齐全的 314 人。"""
    groups = cohorts(archive, diagnosis)
    keep = [g["has_pvc"] & g["has_sinus"] for g in groups]
    return {
        k: np.concatenate([g[k][m] for g, m in zip(groups, keep, strict=True)])
        for k in ("x", "site")
    }


def virtual(
    library: Library, sites: np.ndarray, seed: int, noise: float = 0.0
) -> np.ndarray:
    """按给定的部位名单逐个抽取不同的虚拟病人，得到与真人人数和部位都相同的一组。"""
    rng = np.random.default_rng([20261229, seed])
    order = iter(rng.permutation(len(library.site)))
    rows = []
    for site in sites:
        for person in order:
            beats = np.flatnonzero(library.site[person] == site)
            if len(beats):
                break
        else:
            raise ValueError("虚拟病人不够，无法配齐部位")
        beat = library.ectopic[person, rng.choice(beats)]
        rows.append(np.concatenate((beat, library.sinus[person])))
    x = np.array(rows, dtype=float)
    return x + rng.normal(0, noise, x.shape) if noise else x


def fitted(
    x: np.ndarray, y: np.ndarray, test: np.ndarray, c: float, n: int
) -> np.ndarray:
    """样本少于特征数时先换到样本张成的空间，结果相同而计算更快。"""
    mean, sd = x.mean(0), x.std(0)
    sd = np.where(sd == 0, 1, sd)
    u, d, v = np.linalg.svd((x - mean) / sd, full_matrices=False)
    model = LogisticRegression(alpha=1 / c, max_iter=2000).fit(u * d, y)
    p = np.zeros((len(test), n))
    p[:, model.classes_] = model.predict_proba((test - mean) / sd @ v.T)
    return p


def losses(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """给真实部位的概率越低，损失越大。"""
    return -np.log(p[np.arange(len(y)), y].clip(1e-6))


def learn(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[float, float, float]:
    """十折检查同侧部位能学会多少，返回比只按人数猜低多少，以及两者第一名的正确率。"""
    x, n = x.reshape(len(x), -1), int(y.max()) + 1
    p, prior = np.zeros((len(y), n)), np.zeros((len(y), n))
    split = StratifiedKFold(10, shuffle=True, random_state=seed).split(x, y)
    for train, test in split:
        # 正则强度只在训练部分里再分四折选取。
        total = np.zeros(len(PENALTIES))
        inner = StratifiedKFold(4, shuffle=True, random_state=seed)
        for a, b in inner.split(train, y[train]):
            for i, c in enumerate(PENALTIES):
                q = fitted(x[train][a], y[train][a], x[train][b], c, n)
                total[i] += losses(q, y[train][b]).sum()
        best = PENALTIES[int(total.argmin())]
        p[test] = fitted(x[train], y[train], x[test], best, n)
        counts = np.bincount(y[train], minlength=n) + 1
        prior[test] = counts / counts.sum()
    gain = float((losses(prior, y) - losses(p, y)).mean())
    return gain, float((p.argmax(1) == y).mean()), float((prior.argmax(1) == y).mean())


def job(args: tuple[np.ndarray, np.ndarray, int]) -> tuple[float, float, float]:
    """供进程池调用，只忽略线性模型在小样本上的收敛提示。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return learn(*args)


def learning(library: Library, x: np.ndarray, site: np.ndarray, jobs: int) -> dict:
    """同样的人数、部位比例和算法，分别学真人、打乱标签的真人和虚拟病人。"""
    keep = np.isin(site, RIGHT)
    x, site = x[keep].astype(float), site[keep]
    y = np.searchsorted(RIGHT, site)
    tasks = {
        "真人": [(x, y, i) for i in range(6)],
        "打乱标签": [
            (x, np.random.default_rng(i).permutation(y), i) for i in range(12)
        ],
        "虚拟病人": [(virtual(library, site, i, NOISE), y, i) for i in range(6)],
    }
    result = {}
    with ProcessPoolExecutor(jobs) as pool:
        pending = {k: [pool.submit(job, v) for v in rows] for k, rows in tasks.items()}
        for name, items in pending.items():
            gain, top, common = np.mean([f.result() for f in items], axis=0)
            result[name] = {
                "gain": float(gain),
                "top": float(top),
                "most_common": float(common),
            }
    return {"n": len(y), **result}


def members(site: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """属于这几个部位的行号。"""
    return np.flatnonzero(np.isin(site, [NAMES.index(n) for n in names]))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """两种变化方向是否一致，1 表示形状相同，0 表示没有关系。"""
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def halves(
    x: np.ndarray, a: np.ndarray, b: np.ndarray, rng: np.random.Generator
) -> float:
    """把真人随机分成两半，各自算差别再比较方向，反映人数是否足够。"""
    a, b = rng.permutation(a), rng.permutation(b)
    m, n = len(a) // 2, len(b) // 2
    return cosine(
        x[a[:m]].mean(0) - x[b[:n]].mean(0), x[a[m:]].mean(0) - x[b[n:]].mean(0)
    )


def contrasts(
    x: np.ndarray, site: np.ndarray, z: np.ndarray, label: np.ndarray
) -> dict:
    """逐组比较两类部位的平均波形之差，真人与虚拟病人的方向和幅度各差多少。"""
    rng = np.random.default_rng(0)
    out = {}
    for name, (first, second) in CONTRASTS.items():
        a, b = members(site, first), members(site, second)
        observed = x[a].mean(0) - x[b].mean(0)
        c, d = members(label, first), members(label, second)
        expected = z[c].mean(0) - z[d].mean(0)
        out[name] = {
            "n": [len(a), len(b)],
            "repeatable": float(np.mean([halves(x, a, b, rng) for _ in range(400)])),
            "direction": cosine(expected, observed),
            "size": float(np.linalg.norm(observed) / np.linalg.norm(expected)),
        }
    return out


def between(x: np.ndarray, site: np.ndarray, copies: int = 1) -> float:
    """部位平均波形之间的方差，扣除人数有限造成的部分。重抽时这部分会出现两次。"""
    share = np.array([(site == s).mean() for s in RIGHT])
    means = np.stack([x[site == s].mean(0) for s in RIGHT])
    within = sum(
        ((x[site == s] - m) ** 2).sum() for s, m in zip(RIGHT, means, strict=True)
    ) / (len(x) - len(RIGHT))
    spread = share @ ((means - share @ means) ** 2).sum(1)
    return float(spread - copies * within * (len(RIGHT) - 1) / len(x))


def interval(values: list[float]) -> list[float]:
    """按病人重抽得到的 95% 区间。"""
    return np.quantile(values, [0.025, 0.975]).tolist()


def spread(x: np.ndarray, site: np.ndarray, groups: list[np.ndarray]) -> dict:
    """右侧早搏的分散。总方差不看细分部位名，所以部位名标错也不会改变它。"""
    rng = np.random.default_rng(0)
    label = np.tile(site, len(groups))
    pooled = np.concatenate(groups)
    parts = [np.flatnonzero(site == s) for s in RIGHT]
    draws = [
        np.concatenate([rng.choice(p, len(p)) for p in parts]) for _ in range(1000)
    ]
    people = rng.integers(0, len(x), (1000, len(x)))
    out = {
        "部位之间": {
            "real": between(x, site),
            "ci95": interval([between(x[i], site[i], 2) for i in draws]),
            "simulated": float(np.mean([between(g, site) for g in groups])),
        },
        "整个波形": {
            "real": float(x.var(0).sum()),
            "ci95": interval([x[i].var(0).sum() for i in people]),
            "simulated": float(np.mean([g.var(0).sum() for g in groups])),
        },
    }
    for name, (first, second) in list(CONTRASTS.items())[1:5]:
        axis = pooled[members(label, first)].mean(0)
        axis = axis - pooled[members(label, second)].mean(0)
        axis /= np.linalg.norm(axis)
        score = x @ axis
        out[name] = {
            "real": float(score.var()),
            "ci95": interval([score[i].var() for i in people]),
            "simulated": float(np.mean([(g @ axis).var() for g in groups])),
        }
    return out


def measure(runs: Path, archive: Path, diagnosis: Path, jobs: int) -> dict:
    """依次给出能学会多少、波形分散多少、部位差别的方向，返回可以公布的汇总。"""
    library = load_library(current_library(runs)[0])
    rows = real(archive, diagnosis)
    keep = np.isin(rows["site"], DETAILED)
    x, site = rows["x"][keep], rows["site"][keep]
    learned = learning(library, x, site, jobs)
    # 以下只看早搏，前八路就是早搏的八条导联。
    waves = x[:, :8].reshape(len(x), -1).astype(float)
    groups = [
        virtual(library, site, i)[:, :8].reshape(len(site), -1) for i in range(20)
    ]
    right = np.isin(site, RIGHT)
    return {
        "learning": learned,
        "spread": spread(waves[right], site[right], [g[right] for g in groups]),
        "contrasts": contrasts(
            waves, site, np.concatenate(groups), np.tile(site, len(groups))
        ),
    }


def gap(runs: Path, archive: Path, diagnosis: Path, jobs: int) -> bool:
    """重算后存一份到 runs/check/，再与第一阶段报告用的汇总比较。"""
    computed = rounded(measure(runs, archive, diagnosis, jobs))
    target = runs / "check/gap.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(computed, ensure_ascii=False, indent=2) + "\n")
    return check("部位差别", json.loads(NUMBERS.read_text())["gap"], computed)
