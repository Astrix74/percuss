"""核对模拟训练与试验组的边界，以及根据留一损失选择误差档的规则。"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.special import expit, logit

from percuss.anatomy.sites import PATCH_LEFT
from percuss.data.pilot import Pilot
from percuss.infer import network, training
from percuss.infer.calibrate import fit_logit
from percuss.run import save
from percuss.simulate.library import Library


def test_pilot_cannot_change_network_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """固定种子，与只接收模拟数据的训练逐轮比较全部网络参数。"""
    rng = np.random.default_rng(27)
    simulated = rng.normal(size=(40, 16, 40)).astype(np.float32)
    simulated[:, 8:] = simulated[0, 8:]
    labels = np.arange(40)
    pilot = rng.normal(size=(8, 16, 40)).astype(np.float32)
    bank = Library(
        simulated[None, :, :8],
        simulated[:1, 8:],
        np.zeros((1, 40, 3)),
        np.zeros((1, 40), int),
        np.array(["average"]),
        np.array([0]),
    )
    monkeypatch.setattr(training, "load_library", lambda _: bank)
    save(tmp_path / "atlas.npz", labels=labels[None])
    snapshots = []

    def capture(path, model, optimizer, schedule, epoch) -> None:
        """每轮只有一个批次，因此每次参数更新都能看到。"""
        snapshots.append(
            torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()
        )

    monkeypatch.setattr(network, "checkpoint", capture)
    reference = network.train(
        simulated, labels, 0, 2, True, tmp_path / "reference.safetensors"
    )
    expected = snapshots.copy()
    assert len(expected) == network.EPOCHS and not torch.equal(
        expected[0], expected[-1]
    )
    snapshots.clear()
    prediction = training.fit_seed(tmp_path, tmp_path, 2, 0, True, pilot)
    for epoch, (before, after) in enumerate(zip(expected, snapshots, strict=True), 1):
        assert torch.equal(before, after), f"第 {epoch} 轮参数与纯模拟训练不同"
    np.testing.assert_array_equal(prediction, network.probabilities(reference, pilot))


@pytest.mark.parametrize("strong, best", [((2,), 2), ((1, 2), 1), ((0, 1, 2), 0)])
def test_select_strength_by_held_out_side_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strong: tuple[int, ...], best: int
) -> None:
    """为三个误差档指定预测，逐人留一复算损失，检查唯一最小值和并列选择。"""
    sites = np.array([0, 1, 6, 7] * 2)
    left = sites < 6
    n = len(sites)
    wave = np.zeros((n, 8, 40))
    pilot = Pilot(np.arange(n), np.empty(0), left, sites, wave, wave, np.ones(n, bool))
    # 强档把更多概率给正确的一侧，弱档对每个人都给两侧相同的概率。
    scores = [
        np.where(left, 0.9, 0.1) if k in strong else np.full(n, 0.5) for k in range(3)
    ]
    losses = []
    for p in scores:
        correct = []
        for i in range(n):
            others = np.arange(n) != i
            a, b = fit_logit(p[others], left[others])
            estimate = expit(a + b * logit(p[i]))
            correct.append(estimate if left[i] else 1 - estimate)
        losses.append(-np.mean(np.log(correct)))

    calls = []

    def fit_seed(root, output, strength, seed, use_sinus, real) -> np.ndarray:
        """只替换训练，保留实际留一评分和选档流程。"""
        calls.append((strength, seed))
        p = scores[strength][:, None]
        return np.where(PATCH_LEFT, p / PATCH_LEFT.sum(), (1 - p) / (~PATCH_LEFT).sum())

    # 正式流程按人数选择分支，这里不生成案例库，也不启动训练进程。
    settings = {"patients": 3000, "use_sinus": False}
    monkeypatch.setattr(training, "current_library", lambda *_: (tmp_path, settings))
    monkeypatch.setattr(training, "load_library", lambda *_: None)
    monkeypatch.setattr(training, "training_labels", lambda *_: None)
    monkeypatch.setattr(training, "read_pilot", lambda *_: pilot)
    monkeypatch.setattr(training, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(training, "fit_seed", fit_seed)
    monkeypatch.setattr(training, "fit_fold", lambda *_: None)
    monkeypatch.setattr(training, "export_models", lambda *_: None)
    output = training.run_training(tmp_path, tmp_path, 1, {})
    selection = json.loads((output / "selection.json").read_text())
    assert calls[:3] == [(0, 0), (1, 0), (2, 0)]
    np.testing.assert_allclose(selection["losses"], losses, atol=1e-8)
    assert selection["strength"] == best
    assert calls[3:] == [(best, s) for s in range(1, 5)]
