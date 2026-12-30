"""用全部双拍记录拟合已选网络，保存推断所需的张量和数值参数。"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import numpy as np
from safetensors.torch import load_file, save_file
from torch import nn

from percuss.learn.data import Labels, Waves
from percuss.learn.network import Origin, Setting, fit_network, predict
from percuss.learn.validation import Fold, Neural, calibrate, inner_fold
from percuss.run import write_json

# 与外层 25 次分折的种子及各自的训练种子分开。
FINAL_SEED = 20270101


def full_fold(test: np.ndarray) -> Fold:
    """所有人都用于训练，只有检验组参与内折选择，没有外层考试。"""
    pilot = np.flatnonzero(~test)
    people = np.r_[pilot, np.flatnonzero(test)]
    return inner_fold(people, np.empty(0, dtype=int), len(pilot), FINAL_SEED)


@dataclass(frozen=True)
class Ensemble:
    """同一输入上的多个起点网络。先对种子取平均，再按两个温度校准。"""

    models: nn.ModuleList
    center: np.ndarray
    scale: np.ndarray
    temperatures: tuple[float, float]
    setting: Setting
    length: int
    seeds: tuple[int, ...]

    def predict(self, waves: Waves) -> np.ndarray:
        """用训练阶段的尺度处理新输入，按人输出十一部位联合概率。"""
        if (
            waves.amplitude.shape[1] != len(self.center)
            or waves.x.shape[2] != self.length
        ):
            raise ValueError("波形长度或幅度列数与训练输入不符。")
        x = waves.normalize(self.center, self.scale)
        people = np.arange(len(x.offsets) - 1)
        prob = np.mean(
            [predict(cast(Origin, m), x, people) for m in self.models], axis=0
        )
        return calibrate(prob, self.temperatures)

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

    @classmethod
    def read(cls, folder: Path) -> "Ensemble":
        """按记录的维数重建网络，并严格检查每个种子的张量。"""
        meta = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
        length, seeds = meta["length"], tuple(meta["seeds"])
        center = np.asarray(meta["center"], dtype=float)
        models = nn.ModuleList([Origin(length, len(center)) for _ in seeds])
        models.load_state_dict(load_file(folder / "weights.safetensors"), strict=True)
        models.eval()
        return cls(
            models,
            center,
            np.asarray(meta["scale"]),
            tuple(meta["temperatures"]),
            Setting(**meta["setting"]),
            length,
            seeds,
        )


def fit_all(
    method: Neural, fold: Fold, y: Labels, setting: Setting, temps: tuple[float, float]
) -> Ensemble:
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
    return Ensemble(models, center, scale, temps, setting, x.x.shape[2], seeds)
