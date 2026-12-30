"""分开部位之间和同一部位内的分散。checks cause 用同一套真人权重比较各组，在 docs/research/cause.json 只报告汇总。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from checks.cause.cases import LEFT, RIGHT
from checks.simulation.comparison import (
    match_sites,
    median_correlation,
    real_groups,
    wave_inputs,
)
from percuss.anatomy.sites import DETAILED
from percuss.data.pilot import Pilot
from percuss.learn.records import dataset
from percuss.signal.prepare import duration


def interval(values: np.ndarray) -> list:
    """同一次重抽先计算差值，再取两端各百分之二点五。"""
    return np.quantile(values, [0.025, 0.975], axis=0).tolist()


def correlation(first: np.ndarray, second: np.ndarray) -> float:
    """沿时间和指定导联合并计算相关。"""
    return float(np.corrcoef(first.ravel(), second.ravel())[0, 1])


def widths(waves: np.ndarray) -> np.ndarray:
    """逐拍按正式规格计算毫秒宽度。"""
    return np.asarray([duration(wave) for wave in waves], float)


def balance(
    labels: np.ndarray, sites: np.ndarray, shares: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """先保留同一部位内的相对权重，再让每个部位的总权重等于真人占比。"""
    if (
        np.any(shares <= 0)
        or np.any(weights < 0)
        or not np.isfinite(weights).all()
        or not np.isclose(shares.sum(), 1)
    ):
        raise ValueError("权重必须非负，各部位比例必须为正且总和为一。")
    result = np.zeros(len(labels), float)
    for site, share in zip(sites, shares, strict=True):
        keep = labels == site
        total = weights[keep].sum()
        if not total > 0:
            raise ValueError("目标部位缺少有效样本。")
        result[keep] = weights[keep] * (share / total)
    return result


@dataclass(frozen=True)
class Spread:
    """各部位中心与全体均值之差形成部位间方差，逐拍相对各自中心的偏差形成部位内方差。"""

    mean: np.ndarray
    between: np.ndarray
    within: np.ndarray

    def summary(self, reference: "Spread") -> dict[str, float]:
        """合并各导联方差，单独保留 V2、V3 以及第一导联与真人均值的相关。"""
        total = self.between + self.within
        return {
            "total": float(total.sum()),
            "between": float(self.between.sum()),
            "within": float(self.within.sum()),
            "v2_v3": float(total[3:5].sum()),
            "lead_i": correlation(self.mean[0], reference.mean[0]),
        }


def spread(
    waves: np.ndarray,
    labels: np.ndarray,
    sites: np.ndarray,
    shares: np.ndarray,
    weights: np.ndarray | None = None,
) -> Spread:
    """用全方差公式按部位配平，不扣除样本量有限的影响。"""
    values = waves.astype(float, copy=False)
    if weights is None:
        weights = np.ones(len(labels))
    mass = balance(labels, sites, shares, weights)
    means = []
    within = np.zeros(values.shape[1:], float)
    for site, share in zip(sites, shares, strict=True):
        keep = labels == site
        mean = np.tensordot(mass[keep], values[keep], 1) / share
        means.append(mean)
        within += np.tensordot(mass[keep], (values[keep] - mean) ** 2, 1)
    overall = np.tensordot(shares, np.stack(means), 1)
    between = np.tensordot(shares, (np.stack(means) - overall) ** 2, 1)
    return Spread(overall, between, within)


@dataclass(frozen=True)
class Sample:
    """一侧有明确部位的双拍人群，部位顺序与模拟起点一致。"""

    x: np.ndarray
    labels: np.ndarray
    sites: np.ndarray

    @property
    def shares(self) -> np.ndarray:
        """按每个部位的人数计算目标权重。"""
        return np.array([(self.labels == site).mean() for site in self.sites])

    @property
    def reference(self) -> Spread:
        """以真人早搏均值为方向对照。"""
        return spread(self.x[:, :8], self.labels, self.sites, self.shares)


@dataclass(frozen=True)
class Cohort:
    """保留全部双拍波形与试验组掩码，不保存病人编号。"""

    x: np.ndarray
    labels: np.ndarray
    pilot: Pilot

    @classmethod
    def read(cls, archive: Path, diagnosis: Path) -> "Cohort":
        """只从两份公开原件得到 314 人。试验组用来核对相关和宽度，未知部位仍计入宽度。"""
        records = dataset(archive, diagnosis)
        site = records.labels.site
        labels = np.where(site >= 0, DETAILED[site], -1)
        x = records.short.x
        use = ~records.test
        pilot = Pilot(
            np.flatnonzero(use),
            np.empty(0, int),
            records.labels.side[use] == 0,
            labels[use],
            x[use, :8],
            x[use, 8:],
            np.ones(use.sum(), bool),
        )
        result = cls(x.astype(float), labels, pilot)
        if (int(use.sum()), len(result.side(RIGHT).x), len(result.side(LEFT).x)) != (
            80,
            202,
            68,
        ):
            raise ValueError("公开原件的试验组或两侧已知部位人数与原分析不符。")
        return result

    def side(self, sites: np.ndarray) -> Sample:
        """按指定一侧保留已知细分部位的人。"""
        keep = np.isin(self.labels, sites)
        return Sample(self.x[keep], self.labels[keep], sites)


def wave_checks(
    pilot: Pilot, wave: np.ndarray, site: np.ndarray, sinus: np.ndarray
) -> dict:
    """沿用物理对照的部位匹配和试验组范围，模拟宽度按原试验间隔抽取。"""
    simulated = match_sites(pilot, {"site": site, "ectopic": wave, "sinus": sinus})
    result = {}
    for name, group, real, all_waves in zip(
        ("right", "left", "sinus"),
        simulated,
        wave_inputs(pilot),
        real_groups(pilot),
        strict=True,
    ):
        result[name] = {
            "correlation": median_correlation(group, real),
            "width": float(np.median(widths(group[:: max(1, len(group) // 600)]))),
            "real_width": float(np.median(widths(all_waves))),
        }
    return result
