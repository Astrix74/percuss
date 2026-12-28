"""检查训练误差、断点和恢复后的权重。"""

from pathlib import Path

import numpy as np
import pytest
import torch

from percuss.infer import network
from percuss.infer.network import augment


def test_augmentation() -> None:
    """模拟器误差和测量误差都不能给缺失的正常心跳填入伪信号。"""
    torch.manual_seed(12)
    for level in (0, 1, 2):
        result = network.augment(torch.ones(100, 16, 40), level, False)
        assert torch.count_nonzero(result[:, 8:]) == 0
        paired = network.augment(torch.ones(100, 16, 40), level, True)
        removed = (paired[:, 8:] == 0).all(dim=2).all(dim=1).sum()
        assert 0 < removed < 100


def test_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """模拟第三轮结束时退出，断点续训和从头跑完的所有参数应逐位相同。"""
    x = np.random.default_rng(14).normal(size=(32, 16, 40)).astype(np.float32)
    labels = np.arange(32)
    reference = network.train(x, labels, 3, 1, True, tmp_path / "all.safetensors")
    checkpoint = network.checkpoint

    def interrupt(*args) -> None:
        """将一次中断安排在完整的断点文件落盘后。"""
        checkpoint(*args)
        if args[-1] == 3:
            raise InterruptedError

    with monkeypatch.context() as context:
        context.setattr(network, "checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            network.train(x, labels, 3, 1, True, tmp_path / "resume.safetensors")
    resumed = network.train(x, labels, 3, 1, True, tmp_path / "resume.safetensors")
    for key, value in reference.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[key])


def test_augment_levels() -> None:
    """3 倍沿用非零档的随机抽样序列，0、1、2 倍的既有行为另有逐位存档复核。"""
    x = torch.ones(40, 16, 40)
    torch.manual_seed(102)
    a = augment(x, 2, True)
    expected = torch.get_rng_state()
    torch.manual_seed(102)
    b = augment(x, 3, True)
    assert not torch.equal(a, b)
    assert torch.equal(torch.get_rng_state(), expected)
    assert torch.count_nonzero(augment(x, 3, False)[:, 8:]) == 0
    with pytest.raises(ValueError):
        augment(x, 4, True)
