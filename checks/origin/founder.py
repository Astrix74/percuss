"""按 ECGFounder 的十二导联实现提取分类前特征，原作者为 Shenda Hong 等。

由 uv run python -m checks origin 和 origin-final 调用，核对后的权重存入 runs/models/ecgfounder/。
"""

# Copyright (c) 2025 PKUDigitalHealth
# 改自 ECGFounder 的 net1d.py，完整 MIT 许可见 THIRD_PARTY.md。

import codecs
import hashlib
from pathlib import Path
from typing import cast

import numpy as np
import torch
from numpy._core.multiarray import scalar
from safetensors.torch import load_file, save_file
from scipy.signal import butter, filtfilt, iirnotch, medfilt
from torch import nn
from torch.nn import functional as F

WEIGHT = Path("runs/models/ecgfounder/12_lead_ECGFounder.pth")
SAFE = WEIGHT.with_suffix(".safetensors")
SAFE_SHA256 = "b5b269d8661c58632b5ef2f926089279ec25c0b6a68653a3f4d3a58bf3d52dde"
SHA256 = "ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997"
SIZE = 369942585


def preprocess(signal: np.ndarray) -> np.ndarray:
    """对已按标准顺序排列的十二导联做作者的滤波、去基线和全段标准化。"""
    if signal.shape != (12, 5000):
        raise ValueError("需要 500 Hz 的十秒十二导联。")
    x = filtfilt(*iirnotch(50, 30, 500), signal, axis=-1)
    b, a = cast(
        tuple[np.ndarray, np.ndarray],
        butter(4, [0.67, 40], btype="bandpass", output="ba", fs=500),
    )
    x = filtfilt(b, a, x, axis=-1)
    x = x - medfilt(x, kernel_size=(1, 201))
    return ((x - x.mean()) / (x.std() + 1e-8)).astype(np.float32)


class Conv(nn.Module):
    """两端补零，使卷积后时间长度等于原长除以步长向上取整。"""

    def __init__(
        self, incoming: int, width: int, kernel: int, stride: int = 1, groups: int = 1
    ):
        """保持原权重的子层名称。"""
        super().__init__()
        self.conv = nn.Conv1d(incoming, width, kernel, stride=stride, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """奇数个补点时，右边多补一点。"""
        step = self.conv.stride[0]
        padding = max(0, self.conv.kernel_size[0] - 1 - (x.shape[-1] - 1) % step)
        return self.conv(F.pad(x, (padding // 2, padding - padding // 2)))


def swish(x: torch.Tensor) -> torch.Tensor:
    """沿用作者的逐点激活计算顺序。"""
    return x * torch.sigmoid(x)


class Block(nn.Module):
    """每个残差块有三层卷积和通道门控。按作者设置，保留归一化参数但前向不用。"""

    def __init__(self, incoming: int, width: int, first: bool, down: bool):
        """每段第一个块将时间减半，整网第一个块跳过第一次激活。"""
        super().__init__()
        self.first = first
        self.down = down
        self.bn1 = nn.BatchNorm1d(incoming)
        self.conv1 = Conv(incoming, width, 1)
        self.bn2 = nn.BatchNorm1d(width)
        self.conv2 = Conv(width, width, 16, 2 if down else 1, width // 16)
        self.bn3 = nn.BatchNorm1d(width)
        self.conv3 = Conv(width, width, 1)
        self.se_fc1 = nn.Linear(width, width // 2)
        self.se_fc2 = nn.Linear(width // 2, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """在残差支路上先对时间池化，再在通道两端对称补零。"""
        y = self.conv1(x if self.first else swish(x))
        y = self.conv3(swish(self.conv2(swish(y))))
        gate = torch.sigmoid(self.se_fc2(swish(self.se_fc1(y.mean(-1)))))
        if self.down:
            x = F.max_pool1d(F.pad(x, (0, 1)), 2)
        gap = y.size(1) - x.size(1)
        return y * gate.unsqueeze(-1) + F.pad(x, (0, 0, gap // 2, gap - gap // 2))


class Stage(nn.Module):
    """一段包含若干同宽残差块。"""

    def __init__(self, incoming: int, width: int, count: int, first: bool):
        """各块编号直接对应作者的权重键。"""
        super().__init__()
        self.block_list = nn.Sequential(
            *(
                Block(incoming if i == 0 else width, width, first and i == 0, i == 0)
                for i in range(count)
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """依次应用本段的残差块。"""
        return self.block_list(x)


class Founder(nn.Module):
    """固定十二导联的七段网络，直接输出分类层之前的 1024 个数。"""

    def __init__(self):
        """第一层将时间减半，再按十二导联模型的通道数和块数建网。"""
        super().__init__()
        self.first_conv = Conv(12, 64, 16, 2)
        self.first_bn = nn.BatchNorm1d(64)
        incoming = 64
        stages = []
        for i, (width, count) in enumerate(
            ((64, 2), (160, 2), (160, 2), (400, 3), (400, 3), (1024, 4), (1024, 4))
        ):
            stages.append(Stage(incoming, width, count, i == 0))
            incoming = width
        self.stage_list = nn.Sequential(*stages)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """在最后一段输出上沿时间求平均。"""
        return self.stage_list(swish(self.first_conv(x))).mean(-1)


def install(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """仅排除分类层，连批归一化的计数器也必须逐项存在。"""
    body = {k: v for k, v in state.items() if not k.startswith("dense.")}
    expected = model.state_dict()
    if set(body) != set(expected) or any(
        body[k].shape != t.shape or body[k].dtype != t.dtype
        for k, t in expected.items()
    ):
        raise ValueError("分类层以外的权重名称、形状或类型不匹配。")
    model.load_state_dict(body, strict=True)


def verify(path: Path) -> None:
    """核对指定版本文件的字节数和校验值。"""
    with path.open("rb") as stream:
        if (
            path.stat().st_size != SIZE
            or hashlib.file_digest(stream, "sha256").hexdigest() != SHA256
        ):
            raise ValueError("ECGFounder 权重校验失败。")


def convert(path: Path) -> Path:
    """只对核验过的检查点临时允许还原一个浮点标量，另存模型参数。"""
    verify(path)
    allowed = [
        (scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        (codecs.encode, "_codecs.encode"),
        np.dtypes.Float64DType,
    ]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    install(Founder(), state)
    out = path.with_suffix(".safetensors")
    tmp = out.with_suffix(".part")
    save_file(state, str(tmp))
    tmp.replace(out)
    return out


def weights() -> Path:
    """首次从指定原件转换，之后只校验并读取张量文件。"""
    if not SAFE.exists():
        convert(WEIGHT)
    with SAFE.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SAFE_SHA256:
            raise ValueError("转换后的 ECGFounder 权重校验失败。")
    return SAFE


def pretrained(path: Path) -> Founder:
    """后续提取只读取已转换的张量文件。"""
    model = Founder()
    install(model, load_file(str(path)))
    return model.eval()
