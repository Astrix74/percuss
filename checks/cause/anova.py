"""同一部位内，起点、解剖和传导各解释多少波形或宽度方差？checks cause --part anova 在留出人群上逐项删除，汇总写入 docs/research/cause.json。"""

import numpy as np

from checks.cause.population import LibrarySample
from checks.cause.stats import Sample, widths


def standardize(values: np.ndarray) -> np.ndarray:
    """用案例库的参数范围统一各列量级，常量列置零。"""
    return (values - values.mean(0)) / np.maximum(values.std(0), 1e-9)


def quadratic(values: np.ndarray) -> np.ndarray:
    """同组参数允许二次项和两两乘积，组与组之间保持相加。"""
    scaled = standardize(values)
    products = [
        scaled[:, i : i + 1] * scaled[:, i + 1 :] for i in range(scaled.shape[1] - 1)
    ]
    return np.column_stack([scaled, scaled**2, *products])


def decompose(
    groups: dict[str, np.ndarray], outcome: np.ndarray, train: np.ndarray
) -> dict[str, float]:
    """比较全模型与每个缺一组的模型。两者在同一留出集上的均方误差之差就是该组的贡献。"""
    response = outcome.reshape(len(outcome), -1)

    def error(omit: str | None) -> float:
        """固定岭惩罚为三，含截距一起求解。波形的误差在所有导联和时刻求和。"""
        design = np.column_stack(
            [np.ones(len(train)), *[x for name, x in groups.items() if name != omit]]
        )
        fit = design[train]
        weights = np.linalg.solve(
            fit.T @ fit + 3 * np.eye(fit.shape[1]), fit.T @ response[train]
        )
        residual = response[~train] - design[~train] @ weights
        return float((residual**2).sum(1).mean())

    baseline = response[~train] - response[train].mean(0)
    total = float((baseline**2).sum(1).mean())
    residual = error(None)
    return {
        "total": total,
        "residual": residual,
        "explained": total - residual,
        **{name: error(name) - residual for name in groups},
    }


def features(sample: LibrarySample, width: bool) -> dict[str, np.ndarray]:
    """波形把传导参数合为一组并保留电极误差，宽度按传导机制分组且不含电极。"""
    torso = sample.library.torso
    shapes, index = np.unique(sample.library.heart, return_inverse=True)
    groups = {
        "heart": np.eye(len(shapes))[index],
        "torso": np.eye(26)[torso],
        "angles": quadratic(sample.columns_for("x", "y", "z")),
        "position": quadratic(sample.columns_for("left", "up", "gap")),
    }
    if width:
        for name, columns in [
            ("purkinje", ("purkinje",)),
            ("entry", ("entry",)),
            ("delay", ("delay",)),
            ("muscle", ("speed", "ratio")),
            ("plateau", ("slope",)),
        ]:
            groups[name] = quadratic(sample.columns_for(*columns))
    else:
        groups["conduction"] = quadratic(
            sample.columns_for("speed", "ratio", "purkinje", "entry", "delay", "slope")
        )
        electrodes = sample.traits[
            :, [key.startswith("electrode_") for key in sample.names]
        ].copy()
        for label in np.unique(torso):
            electrodes[torso == label] -= electrodes[torso == label].mean(0)
        groups["electrodes"] = standardize(electrodes)
    return groups


def analyze(sample: LibrarySample, real: Sample) -> dict:
    """每五人留出第一人，六个部位分别拟合，再按真人比例平均。"""
    train = np.arange(len(sample.traits)) % 5 != 0
    result: dict = {"train": int(train.sum()), "test": int((~train).sum())}
    for name, values in (("wave", sample.waves), ("width", sample.pvc_width)):
        columns = features(sample, name == "width")
        average: dict[str, float] = {}
        for label, share in zip(real.sites, real.shares, strict=True):
            keep = sample.site == label
            rows = sample.people[keep]
            groups = {key: value[rows] for key, value in columns.items()}
            groups["origin"] = quadratic(sample.position[keep])
            parts = decompose(groups, values[keep], train[rows])
            for key, amount in parts.items():
                average[key] = average.get(key, 0.0) + float(share * amount)
        result[name] = average
    result["width"]["conduction"] = sum(
        result["width"][key]
        for key in ("purkinje", "entry", "delay", "muscle", "plateau")
    )
    real_sd = widths(real.x[:, :8]).std()
    result["real_width_variance"] = float(real_sd**2)
    result["square_of_rounded_sd"] = round(float(real_sd)) ** 2
    return result
