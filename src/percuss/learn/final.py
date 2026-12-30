"""用全部双拍记录拟合已选网络，保存推断所需的张量和数值参数。"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
from torch import nn

from percuss.infer.ensemble import Ensemble
from percuss.learn.data import Labels
from percuss.learn.network import Setting, fit_network
from percuss.learn.validation import Fold, Neural, inner_fold
from percuss.run import write_json

# 与外层 25 次分折的种子及各自的训练种子分开。
FINAL_SEED = 20270101


def full_fold(test: np.ndarray) -> Fold:
    """所有人都用于训练，只有检验组参与内折选择，没有外层考试。"""
    pilot = np.flatnonzero(~test)
    people = np.r_[pilot, np.flatnonzero(test)]
    return inner_fold(people, np.empty(0, dtype=int), len(pilot), FINAL_SEED)


@dataclass(frozen=True)
class Trained(Ensemble):
    """保留拟合设置和种子，导出时与推断参数一起记录。"""

    setting: Setting
    seeds: tuple[int, ...]

    def save(self, folder: Path) -> None:
        """同一方法的全部种子保存在一个张量文件中，参数和设置另存为 JSON。"""
        folder.mkdir(parents=True, exist_ok=True)
        save_file(self.models.state_dict(), folder / "weights.safetensors")
        write_json(
            folder / "settings.json",
            {
                "center": self.center.tolist(),
                "scale": self.scale.tolist(),
                "temperatures": self.temperatures,
                "setting": asdict(self.setting),
                "length": self.length,
                "seeds": self.seeds,
            },
        )


def fit_all(
    method: Neural, fold: Fold, y: Labels, setting: Setting, temps: tuple[float, float]
) -> Trained:
    """用同一内折选出的设置和温度，在全体训练者上按外折的种子规则拟合。"""
    waves = method.waves
    center, scale = waves.statistics(fold.train)
    x = waves.normalize(center, scale)
    seeds = tuple(fold.seed + 10 + i for i in range(method.seeds))
    models = nn.ModuleList(
        [
            fit_network(x, fold.train, y, setting, seed, method.start(i))
            for i, seed in enumerate(seeds)
        ]
    )
    return Trained(models, center, scale, temps, x.x.shape[2], setting, seeds)
