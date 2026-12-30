"""人群比例和起点离中心的距离能解释多出的分散吗？checks cause --part population 重加权正式案例库，汇总写到 docs/research/cause.json。"""

from dataclasses import dataclass

import numpy as np

from checks.cause.cases import RIGHT, Paths
from checks.cause.stats import Sample, balance, correlation, interval, spread, widths
from percuss.run import save
from percuss.simulate.library import Library, current_library, load_library


@dataclass(frozen=True)
class LibrarySample:
    """保留右侧每拍在案例库中的人和列，按人赋权、按拍取波形和位置。"""

    library: Library
    names: list[str]
    traits: np.ndarray
    people: np.ndarray
    columns: np.ndarray
    pvc_width: np.ndarray
    sinus_width: np.ndarray

    @classmethod
    def read(cls, paths: Paths) -> "LibrarySample":
        """从正式库重算宽度。早搏按人和拍排序，正常心跳每人只算一次。"""
        source, _ = current_library(paths.runs)
        library = load_library(source)
        people, columns = np.nonzero(np.isin(library.site, RIGHT))
        blocks = []
        names = []
        for path in sorted((source / "blocks").glob("*.npz")):
            with np.load(path) as part:
                names = part["trait_names"][0].tolist()
                blocks.append(part["traits"])
        traits = np.concatenate(blocks)
        if len(traits) != 4500 or len(library.site) != len(traits):
            raise ValueError("分散分析需要正式的 4500 人案例库。")
        cache = paths.root / "widths.npz"
        if not cache.exists():
            save(
                cache,
                pvc=widths(library.ectopic[people, columns]),
                sinus=widths(library.sinus),
            )
        with np.load(cache) as data:
            return cls(
                library, names, traits, people, columns, data["pvc"], data["sinus"]
            )

    @property
    def site(self) -> np.ndarray:
        """取出每拍的部位。"""
        return self.library.site[self.people, self.columns]

    @property
    def waves(self) -> np.ndarray:
        """按右侧早搏提取八导联的四十点波形。"""
        return self.library.ectopic[self.people, self.columns].astype(float)

    @property
    def position(self) -> np.ndarray:
        """返回每拍在心脏坐标系里的起点。"""
        return self.library.position[self.people, self.columns]

    def columns_for(self, *names: str) -> np.ndarray:
        """按名字取传导或摆放参数，避免依赖列号。"""
        return self.traits[:, [self.names.index(name) for name in names]]


def population_weights(sample: LibrarySample) -> dict[str, np.ndarray]:
    """躯干网格每档一个标准差，连续量以范围中点为均值、四分之一跨度为标准差。"""
    torso = sample.library.torso
    width, depth = divmod(torso - 1, 5)
    body = np.where(
        torso == 0, 1, np.exp(-0.5 * (width - 2) ** 2 - 0.5 * (depth - 2) ** 2)
    )

    def central(*names: str) -> np.ndarray:
        """各项独立收窄，越靠近中心的个体权重越大。"""
        values = sample.columns_for(*names)
        center = (values.max(0) + values.min(0)) / 2
        return np.prod(
            np.exp(-0.5 * ((values - center) / (0.25 * np.ptp(values, 0))) ** 2), axis=1
        )

    typical = body * central("x", "y", "z")
    adjusted = (
        typical
        * central("purkinje", "speed", "ratio", "entry", "delay")
        * central("left", "up", "gap")
    )
    return {"uniform": np.ones(len(torso)), "population": typical, "narrow": adjusted}


def weighted_widths(pvc: np.ndarray, sinus: np.ndarray, mass: np.ndarray) -> dict:
    """用同一组权重计算两种心跳宽度的标准差和相关。"""
    first = pvc - mass @ pvc
    second = sinus - mass @ sinus
    sd_pvc = np.sqrt(mass @ (first**2))
    sd_sinus = np.sqrt(mass @ (second**2))
    return {
        "width_sd": float(sd_pvc),
        "sinus_sd": float(sd_sinus),
        "correlation": float(mass @ (first * second) / (sd_pvc * sd_sinus)),
    }


def central_beats(sample: LibrarySample, real: Sample) -> dict:
    """在每颗心脏的每个部位内按到坐标中位数的距离筛选，保留分位点上的并列。"""
    position = sample.position
    hearts = sample.library.heart[sample.people]
    site = sample.site
    masks = {str(level): np.zeros(len(site), bool) for level in (25, 5)}
    for heart in np.unique(hearts):
        for label in RIGHT:
            group = (hearts == heart) & (site == label)
            points = position[group]
            distance = np.linalg.norm(points - np.median(points, axis=0), axis=1)
            for level, mask in masks.items():
                mask[group] = distance <= np.quantile(distance, int(level) / 100)
    waves = sample.waves
    return {
        level: spread(waves[mask], site[mask], RIGHT, real.shares).summary(
            real.reference
        )
        for level, mask in masks.items()
    }


def leading_direction(sample: LibrarySample, mass: np.ndarray, real: Sample) -> dict:
    """按模拟方差由大到小排列主方向，比较真人投影及起点前后位置的相关。"""
    waves = sample.waves.reshape(len(mass), -1)
    centered = waves - mass @ waves
    weighted = centered * np.sqrt(mass[:, None])
    variance, axes = np.linalg.eigh(weighted.T @ weighted)
    actual = real.x[:, :8].reshape(len(real.x), -1)
    projected = ((actual - actual.mean(0)) @ axes).var(0)
    largest = int(np.argmax(variance - projected))
    axis = axes[:, largest]
    return {
        "simulation": float(variance[largest]),
        "real": float(projected[largest]),
        "lead_share": (axis.reshape(8, 40) ** 2).sum(1).tolist(),
        "position_correlation": abs(
            correlation(centered @ axis, sample.position[:, 1])
        ),
    }


def analyze(sample: LibrarySample, real: Sample) -> dict:
    """给体形、摆放和传导加权前后都配平部位人数，真人按人重抽两千次。"""
    reference = real.reference
    pvc = widths(real.x[:, :8])
    sinus = widths(real.x[:, 8:])
    draws = np.random.default_rng(0).integers(0, len(pvc), (2000, len(pvc)))
    observed: dict = reference.summary(reference)
    observed.update(weighted_widths(pvc, sinus, np.full(len(pvc), 1 / len(pvc))))
    observed["correlation_ci95"] = interval(
        np.array([correlation(pvc[i], sinus[i]) for i in draws])
    )
    result = {"real": observed, "central": central_beats(sample, real)}
    waves = sample.waves
    for name, weights in population_weights(sample).items():
        per_beat = weights[sample.people]
        mass = balance(sample.site, RIGHT, real.shares, per_beat)
        row = spread(waves, sample.site, RIGHT, real.shares, per_beat).summary(
            reference
        )
        row["effective_n"] = float(weights.sum() ** 2 / (weights**2).sum())
        row.update(
            weighted_widths(sample.pvc_width, sample.sinus_width[sample.people], mass)
        )
        result[name] = row
        if name == "uniform":
            result["leading_direction"] = leading_direction(sample, mass, real)
    total = result["uniform"]["total"]
    result["explained_fraction"] = (total - result["population"]["total"]) / (
        total - observed["total"]
    )
    return result
