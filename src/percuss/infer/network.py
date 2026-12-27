"""用 CPU 训练三层一维卷积分类器，为每个心跳给出四十八块的概率。"""

import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

BATCH = 256
EPOCHS = 10
TIME = torch.linspace(-1.0, 1.0, 40)
BUMPS = torch.exp(
    -0.5 * ((torch.arange(40)[None] - torch.linspace(0, 39, 9)[:, None]) / 3.5) ** 2
)


def network() -> nn.Sequential:
    """按第 7.2 节接受十六路输入，经两次时间减半输出四十八个分块分数。"""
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


def augment(inputs: torch.Tensor, strength: int, use_sinus: bool) -> torch.Tensor:
    """按第 7.2 节加入测量和模拟偏差，每人两类波形共用同一次导联混合。"""
    if strength not in (0, 1, 2, 3):
        raise ValueError("模拟器误差须为 0、1、2 或 3 倍，3 倍只用于第三阶段对照")
    n = len(inputs)
    signal = inputs
    if strength:
        mixing = torch.eye(8) + (0.2 * strength) * torch.randn(n, 8, 8)
        signal = torch.cat((mixing @ signal[:, :8], mixing @ signal[:, 8:]), dim=1)
        signal = signal + (0.3 * strength) * (torch.randn(n, 16, 9) @ BUMPS)
    shift = torch.randint(-2, 3, (n, 1, 1))
    indices = (torch.arange(40) - shift).remainder(40)
    signal = signal.gather(2, indices.expand(-1, 16, -1))
    signal = signal * (0.85 + 0.30 * torch.rand(n, 16, 1))
    signal = (
        signal + 0.12 * torch.randn_like(signal) + 0.15 * torch.randn(n, 16, 1) * TIME
    )
    if use_sinus:
        signal[torch.rand(n) < 0.2, 8:] = 0
    else:
        signal[:, 8:] = 0
    return signal


def checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.AdamW,
    schedule: torch.optim.lr_scheduler.OneCycleLR,
    epoch: int,
) -> None:
    """把模型、优化器动量与单周期进度原子写到一个无 pickle 文件。"""
    state = optimizer.state_dict()
    tensors = {f"model.{key}": v for key, v in model.state_dict().items()}
    for idx, entry in state["state"].items():
        for key, tensor in entry.items():
            tensors[f"adam.{idx}.{key}"] = tensor
    meta = {
        "epoch": epoch,
        "groups": state["param_groups"],
        "schedule": schedule.state_dict(),
    }
    temp = path.with_suffix(".part")
    save_file(tensors, str(temp), metadata={"progress": json.dumps(meta)})
    temp.replace(path)


def resume(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.AdamW,
    schedule: torch.optim.lr_scheduler.OneCycleLR,
) -> int:
    """恢复最近完整轮次，下一轮的随机顺序由训练种子和轮号重建。"""
    if not path.exists():
        return 0
    with safe_open(str(path), framework="pt", device="cpu") as file:
        meta = json.loads(file.metadata()["progress"])
        weights = {}
        states = {}
        for key in sorted(file.keys()):
            if key.startswith("model."):
                weights[key[6:]] = file.get_tensor(key)
            else:
                _, index, name = key.split(".")
                states.setdefault(int(index), {})[name] = file.get_tensor(key)
    model.load_state_dict(weights)
    optimizer.load_state_dict({"state": states, "param_groups": meta["groups"]})
    schedule.load_state_dict(meta["schedule"])
    return meta["epoch"]


def train(
    inputs: np.ndarray,
    labels: np.ndarray,
    seed: int,
    strength: int,
    use_sinus: bool,
    path: Path,
) -> nn.Module:
    """训练一个种子十轮，按轮次保存断点，最后只留下可发布的模型权重。"""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = network()
    if path.exists():
        model.load_state_dict(load_file(str(path)))
        return model.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    x = torch.from_numpy(np.ascontiguousarray(inputs, dtype=np.float32))
    y = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 0.004, total_steps=EPOCHS * math.ceil(len(x) / BATCH)
    )
    partial = path.with_suffix(".checkpoint")
    first = resume(partial, model, optimizer, schedule)
    last = monotonic()
    for epoch in range(first, EPOCHS):
        torch.manual_seed(seed + 10000 * (epoch + 1))
        order = torch.randperm(len(x))
        for start in range(0, len(x), BATCH):
            batch = order[start : start + BATCH]
            optimizer.zero_grad(set_to_none=True)
            scores = model(augment(x[batch], strength, use_sinus))
            loss = nn.functional.cross_entropy(scores, y[batch])
            loss.backward()
            optimizer.step()
            schedule.step()
            if monotonic() - last >= 48:
                print(
                    f"{path.stem} 第 {epoch + 1} 轮 {start + len(batch)}/{len(x)}",
                    flush=True,
                )
                last = monotonic()
        checkpoint(partial, model, optimizer, schedule, epoch + 1)
        print(f"{path.stem} 已训练 {epoch + 1}/{EPOCHS} 轮", flush=True)
    temp = path.with_suffix(".part")
    save_file(model.state_dict(), str(temp))
    temp.replace(path)
    partial.unlink(missing_ok=True)
    return model.eval()


@torch.no_grad()
def probabilities(model: nn.Module, inputs: np.ndarray) -> np.ndarray:
    """以固定批量计算概率，避免把整场考试的中间激活留在内存里。"""
    x = torch.as_tensor(inputs, dtype=torch.float32)
    return torch.cat([model(batch).softmax(dim=1) for batch in x.split(BATCH)]).numpy()
