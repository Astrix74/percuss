"""推断与训练共用的卷积网络结构，不加载训练工具。"""

from torch import nn

BATCH = 256


def network() -> nn.Sequential:
    """接受十六路输入，经两次时间减半输出四十八个分块分数。"""
    layers = []
    for incoming, outgoing in ((16, 64), (64, 96), (96, 96)):
        layers.extend(
            [
                nn.Conv1d(incoming, outgoing, 5, padding=2),
                nn.BatchNorm1d(outgoing),
                nn.GELU(),
            ]
        )
        if outgoing == 96:
            layers.append(nn.MaxPool1d(2))
    return nn.Sequential(
        *layers,
        nn.Flatten(),
        nn.Dropout(0.2),
        nn.Linear(960, 192),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(192, 48),
    )
