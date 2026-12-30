"""同一个人换了规则会怎样？checks cause 的配对分析按人重抽，保留每次抽到的全部心跳，汇总写到 docs/research/cause.json。"""

from pathlib import Path

import numpy as np

from checks.cause.cases import RIGHT, Paths
from checks.cause.factors import CONDUCTION, PLACEMENT
from checks.cause.stats import Sample, interval, spread


def collect(
    directory: Path, prefix: str, *, numeric: bool = False
) -> dict[str, np.ndarray]:
    """旧的人群和因素计算按躯干文件名字典序合并，躯干试验则按编号合并。"""
    order = range(26) if numeric else sorted(range(26), key=lambda i: f"{i}.npz")
    arrays: dict[str, list[np.ndarray]] = {}
    for torso in order:
        for number in range(3 * torso, 3 * torso + 3):
            with np.load(directory / f"{prefix}{number}.npz") as data:
                for key in data.files:
                    arrays.setdefault(key, []).append(data[key])
    return {k: np.stack(v) for k, v in arrays.items()}


def draws(people: int, count: int) -> np.ndarray:
    """同一行索引用于两种规则，重复抽到同一人的次数也完全相同。"""
    return np.random.default_rng(0).integers(0, people, (count, people))


def sample_waves(wave: np.ndarray, sites: np.ndarray, real: Sample) -> np.ndarray:
    """验证每人每个部位都有同样的拍数，返回人、部位、拍、导联和时间五个维度。"""
    mask = np.isin(sites[0], real.sites)
    labels = sites[:, mask]
    expected = np.repeat(real.sites, labels.shape[1] // len(real.sites))
    if not np.all(labels == expected):
        raise ValueError("各人的模拟起点顺序不一致。")
    return wave[:, mask].reshape(len(sites), len(real.sites), -1, 8, 40).astype(float)


def summary(values: np.ndarray, real: Sample) -> dict:
    """把各部位拍数配成真人比例，汇总第一导联和三种方差。"""
    labels = np.tile(np.repeat(real.sites, values.shape[2]), len(values))
    return spread(values.reshape(-1, 8, 40), labels, real.sites, real.shares).summary(
        real.reference
    )


def resampled(values: np.ndarray, shares: np.ndarray, index: np.ndarray) -> np.ndarray:
    """先求每人每部位的一、二阶矩，再按抽中的人数合并，避免复制整批波形。列为总、部位间、V2 与 V3 方差。"""
    people, sites = values.shape[:2]
    mass = np.zeros((len(index), people))
    np.add.at(mass, (np.arange(len(index))[:, None], index), 1)
    mass /= index.shape[1]
    centers = values.mean(2).reshape(people, -1)
    means = (mass @ centers).reshape(len(index), sites, 8, 40)
    pooled = np.einsum("s,bslt->blt", shares, means)
    second = np.einsum("s,nslt->nlt", shares, (values**2).mean(2))
    variance = mass @ second.sum(2) - (pooled**2).sum(2)
    between = np.einsum("s,bslt->b", shares, (means - pooled[:, None]) ** 2)
    return np.column_stack([variance.sum(1), between, variance[:, 3:5].sum(1)])


def factors(paths: Paths, real: Sample) -> dict:
    """按原先的比较顺序，从六种激动与五种摆放中报告单项对照及去除流出道快速层后的摆放对照。"""
    data = collect(paths.root / "factors", "")
    wave, site = data["wave"], data["site"]
    if not np.array_equal(site[0], np.repeat(RIGHT, 2)):
        raise ValueError("因素检查需要右侧六部位各两拍。")
    index = draws(len(wave), 200)
    baseline = resampled(sample_waves(wave[:, 0, 0], site, real), real.shares, index)
    rows = {}
    for i, activation in enumerate(CONDUCTION):
        for j, pose in enumerate(PLACEMENT):
            if j and activation not in ("baseline", "no_outflow"):
                continue
            values = sample_waves(wave[:, i, j], site, real)
            row = summary(values, real)
            difference = resampled(values, real.shares, index) - baseline
            row["total_minus_baseline_ci95"] = interval(difference[:, 0])
            rows[f"{activation}/{pose}"] = row
    reference = real.reference
    return {
        "people": len(wave),
        "draws": len(index),
        "real": reference.summary(reference),
        "conditions": rows,
    }
