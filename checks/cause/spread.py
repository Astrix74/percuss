"""部位名标错能否解释分散，模拟与真人差别的方向是否相同？checks cause --part spread 重建结果页各自的抽样，写入 docs/research/cause.json。"""

import numpy as np

from checks.cause.cases import RIGHT, Paths
from checks.cause.stats import Cohort, Sample, interval
from checks.clinical.gap import CONTRASTS, between, cosine, halves, members, virtual
from percuss.anatomy.sites import DETAILED
from percuss.audit.exam import wave_batch
from percuss.audit.worlds import WORLDS, audit_root
from percuss.infer.folds import folds
from percuss.simulate.library import Library


def within(waves: np.ndarray, labels: np.ndarray) -> float:
    """先把各部位的残差相加，再扣除六个中心占用的自由度。"""
    residual = 0.0
    for site in RIGHT:
        group = waves[labels == site]
        residual += float(((group - group.mean(0)) ** 2).sum())
    return residual / (len(labels) - len(RIGHT))


def scatter(real: Sample, simulated: list[np.ndarray]) -> dict:
    """十二批右侧抽样分别扣除小样本偏差。真人在部位内按人重抽，再检查打乱部分部位名的影响。"""
    labels = real.labels
    x = real.x[:, :8].reshape(len(labels), -1)
    rng = np.random.default_rng(0)
    parts = [np.flatnonzero(labels == site) for site in RIGHT]
    draws = []
    for _ in range(1000):
        index = np.concatenate([rng.choice(rows, len(rows)) for rows in parts])
        draws.append(between(x[index], labels[index], 2))
    pooled = np.concatenate(simulated)
    answers = np.tile(labels, len(simulated))
    changed = {}
    for percent in (0, 20, 40, 50, 60):
        shuffled = answers.copy()
        selected = rng.random(len(shuffled)) < percent / 100
        shuffled[selected] = rng.permutation(shuffled[selected])
        changed[str(percent)] = between(pooled, shuffled)
    return {
        "real": {
            "between": between(x, labels),
            "between_ci95": interval(np.asarray(draws)),
            "within": within(x, labels),
        },
        "simulation": {
            "between": float(np.mean([between(group, labels) for group in simulated])),
            "within": float(np.mean([within(group, labels) for group in simulated])),
        },
        "shuffled_percent": changed,
    }


def contrasts(
    x: np.ndarray, labels: np.ndarray, simulated: np.ndarray, answers: np.ndarray
) -> dict:
    """模拟取十二批十一部位样本。真人每分半一次紧接着打乱一次，保持原来的随机次序。"""
    rng = np.random.default_rng(0)
    result = {}
    for name, (first, second) in CONTRASTS.items():
        a, b = members(labels, first), members(labels, second)
        actual = x[a].mean(0) - x[b].mean(0)
        predicted = simulated[members(answers, first)].mean(0) - simulated[
            members(answers, second)
        ].mean(0)
        repeat = []
        null = []
        for _ in range(400):
            repeat.append(halves(x, a, b, rng))
            shuffled = rng.permutation(np.r_[a, b])
            one, two = shuffled[: len(a)], shuffled[len(a) :]
            mid_a, mid_b = len(a) // 2, len(b) // 2
            null.append(
                cosine(
                    x[one[:mid_a]].mean(0) - x[two[:mid_b]].mean(0),
                    x[one[mid_a:]].mean(0) - x[two[mid_b:]].mean(0),
                )
            )
        result[name] = {
            "repeatable": float(np.mean(repeat)),
            "shuffled_ci95": interval(np.array(null)),
            "direction": cosine(actual, predicted),
            "size": float(np.linalg.norm(actual) / np.linalg.norm(predicted)),
        }
    return result


def projections(real: Sample, groups: list[np.ndarray]) -> dict:
    """固定模拟的部位差方向，再投影所有右侧真人，不使用真人细分部位来分组计算总方差。"""
    x = real.x[:, :8].reshape(len(real.labels), -1)
    labels = np.tile(real.labels, len(groups))
    pooled = np.concatenate(groups)
    rng = np.random.default_rng(0)
    result = {}
    for name, (first, second) in list(CONTRASTS.items())[1:5]:
        direction = pooled[members(labels, first)].mean(0) - pooled[
            members(labels, second)
        ].mean(0)
        direction /= np.linalg.norm(direction)
        projected = x @ direction
        draws = rng.integers(0, len(x), (2000, len(x)))
        centers = np.array(
            [(pooled[labels == site] @ direction).mean() for site in RIGHT]
        )
        result[name] = {
            "real": float(projected.var()),
            "ci95": interval(projected[draws].var(1)),
            "simulation": float(
                np.mean([(group @ direction).var() for group in groups])
            ),
            "between": float(real.shares @ ((centers - real.shares @ centers) ** 2)),
        }
    totals = [x[rng.integers(0, len(x), len(x))].var(0).sum() for _ in range(500)]
    result["整个波形"] = {
        "real": float(x.var(0).sum()),
        "ci95": interval(np.array(totals)),
        "simulation": float(np.mean([group.var(0).sum() for group in groups])),
    }
    return result


def worlds(paths: Paths, real: Sample) -> dict:
    """读取十八个已完成的模拟考试世界，按真人部位比例合并五折的部位中心。"""
    parts = folds(paths.runs)
    result = {}
    for name in WORLDS:
        groups = [wave_batch(audit_root(paths.runs), name, part) for part in parts]
        sites = np.concatenate([g["site"].ravel() for g in groups])
        waves = np.concatenate([g["ectopic"].reshape(-1, 320) for g in groups]).astype(
            float
        )
        means = np.array([waves[sites == site].mean(0) for site in RIGHT])
        center = real.shares @ means
        result[name] = float(real.shares @ ((means - center) ** 2).sum(1))
    return result


def analyze(paths: Paths, library: Library, cohort: Cohort) -> dict:
    """结果页只抽右侧，报告先按十一部位配齐再取右侧。分别保留这两个总方差。"""
    right = cohort.side(RIGHT)
    known = cohort.side(DETAILED)
    keep = np.isin(known.labels, RIGHT)

    def samples(sample: Sample) -> list[np.ndarray]:
        """每批每人只抽一拍，统计分散时不加测量噪声。"""
        return [
            virtual(library, sample.labels, seed)[:, :8].reshape(len(sample.labels), -1)
            for seed in range(20)
        ]

    groups = samples(right)
    all_sites = samples(known)
    return {
        "scatter": scatter(right, groups[:12]),
        "contrasts": contrasts(
            cohort.x[:, :8].reshape(len(cohort.x), -1),
            cohort.labels,
            np.concatenate(all_sites[:12]),
            np.tile(known.labels, 12),
        ),
        "projections": projections(right, groups),
        "report_total": float(
            np.mean([waves[keep].var(0).sum() for waves in all_sites])
        ),
        "worlds": worlds(paths, right),
    }
