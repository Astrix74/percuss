"""为 checks value 和 checks origin 提取网络特征与公式分数，返回数组供线性对照使用。"""

import numpy as np
import torch
from safetensors.torch import load_file

from percuss.infer.bundle import MODEL, verify
from percuss.infer.network import BATCH, network
from percuss.metrics.formulas import rules

YOSHIDA = 1.5


@torch.no_grad()
def embedding(models: list[torch.nn.Sequential], x: np.ndarray) -> np.ndarray:
    """接上五个网络倒数第二层的输出，每个网络 192 个数。"""
    batches = torch.as_tensor(x, dtype=torch.float32).split(BATCH)
    return np.concatenate(
        [torch.cat([m[:-1](b) for b in batches]).numpy() for m in models], axis=1
    ).astype(float)


def packaged() -> list[torch.nn.Sequential]:
    """核对校验值后载入随包的五个网络。"""
    verify()
    models = []
    for i in range(5):
        model = network()
        model.load_state_dict(load_file(str(MODEL / f"model-{i}.safetensors")))
        models.append(model.eval())
    return models


def untrained(group: int = 0) -> list[torch.nn.Sequential]:
    """同样结构、只有随机初值的五个网络，用来分开网络结构和虚拟病人的作用。group 选另一组初值。"""
    models = []
    for i in range(5):
        torch.manual_seed(20261230 + 100 * group + i)
        models.append(network().eval())
    return models


def formula(x: np.ndarray) -> np.ndarray:
    """Yoshida 比值离原文阈值多远，正值偏左。只取对数并截到正负三，不用本批真人调阈值。"""
    index = rules(x)[0]
    # V3 没有向上的波时比值趋于无穷，按最偏右处理。
    ratio = np.where(np.isfinite(index), index, np.inf)
    with np.errstate(divide="ignore"):
        value = np.clip(np.log(YOSHIDA) - np.log(ratio), -3, 3)
    return np.column_stack((value / 2, -value / 2))
