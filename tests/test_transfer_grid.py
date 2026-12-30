"""用无临床答案的合成输入核对训练、冻结校准、逆置换与跨折汇总。"""

from pathlib import Path

import numpy as np
import pytest
import torch

from checks import transfer as tr
from checks.bench.site_models import train
from checks.transfer_grid import aggregate, sensitivity, trial_id
from checks.transfer_models import calibrate, fit_model, transforms
from checks.transfer_run import predict_shuffled


def test_calibration_boundaries_and_choice() -> None:
    """高置信错误应使最优逆温度下降，固定同侧变换必须保持两侧概率。"""
    y = np.tile(np.arange(11), 4)
    wrong = np.where(y == 0, 1, 0)
    wrong[y >= 5] = np.where(y[y >= 5] == 5, 6, 5)
    choice = np.where(np.arange(len(y)) < 22, y, wrong)
    p = 0.999 * np.eye(11)[choice] + 0.001 / 11
    a, b = calibrate(p, y)
    assert 0 < b < a < 1
    prior = np.arange(1, 12) / 66
    out = transforms(p, prior, a, b)
    for name in ("W", "WP", "WF"):
        np.testing.assert_allclose(out[name][:, :5].sum(1), p[:, :5].sum(1), atol=1e-12)
    assert np.array_equal(out["T"].argmax(1), p.argmax(1))
    assert np.allclose(out["WF"][:, 0] / out["WF"][:, 1], 0.5)
    assert np.allclose(out["TP"][:, 1] / out["TP"][:, 0], 2 * (p[:, 1] / p[:, 0]) ** a)
    assert tr.losses(y, out["W"])[:, 2].mean() < tr.losses(y, p)[:, 2].mean()
    unit = transforms(p, np.ones(11) / 11, 1.0, 1.0)
    for name in ("W", "T", "TP", "P", "WP"):
        np.testing.assert_allclose(unit[name], p, rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        transforms(p, prior, 0, b)
    with pytest.raises(ValueError):
        calibrate(p, y * 0)


def test_calibration_only_sees_training() -> None:
    """评估标签没有传入拟合和变换函数，校准后顺序不依赖另一道题。"""
    rng = np.random.default_rng(111)
    dev = rng.dirichlet(np.ones(11), 55)
    y = np.tile(np.arange(11), 5)
    inv = calibrate(dev, y)
    x = rng.dirichlet(np.ones(11), 30)
    x[0] = np.eye(11)[1]
    a = transforms(x, np.ones(11) / 11, *inv)
    b = transforms(x[::-1], np.ones(11) / 11, *inv)
    for key in a:
        np.testing.assert_allclose(a[key], b[key][::-1], rtol=0, atol=1e-13)
    assert (
        tr.losses(y, transforms(dev, np.ones(11) / 11, *inv)["T"])[:, 0].mean()
        <= tr.losses(y, dev)[:, 0].mean() + 1e-10
    )


@pytest.mark.parametrize("method", ["zheng", "upf", "single-cnn"])
def test_seeded_model_equivalence(method: str) -> None:
    """固定种子复现旧拟合结果，改考试标签不能改变训练或原始预测。"""
    torch.set_num_threads(1)
    rng = np.random.default_rng(2049)
    x = rng.normal(size=(44, 8, 40)).astype(np.float32)
    y = np.tile(np.arange(11), 4)
    unseen = rng.normal(size=(27, 8, 40)).astype(np.float32)
    reference = train(method, x, y, Path("unused"))(unseen)
    predict, info = fit_model(method, x, y, 10 if method != "upf" else 42)
    original = predict(unseen)
    np.testing.assert_allclose(original, reference, rtol=1e-6, atol=1e-7)
    assert info
    labels = np.arange(len(unseen)) % 11
    shuffled = predict_shuffled(predict, unseen, 80)
    tr.losses(labels, shuffled)
    labels[:] = 0
    tr.losses(labels, shuffled)
    np.testing.assert_allclose(
        predict_shuffled(predict, unseen, 86), shuffled, rtol=0, atol=1e-6
    )
    with pytest.raises(ValueError):
        fit_model(method, x, y * 0, 10)


def test_no_crossfold_pseudoreplication() -> None:
    """五折内先平均分数，模拟局部编号不能跨折合并。"""
    y = np.repeat(np.arange(11), 3)
    probs = [0.5 * np.eye(11)[y] + 0.5 / 11, 0.2 * np.eye(11)[y] + 0.8 / 11]
    z = aggregate(y, probs)
    np.testing.assert_allclose(
        z[:, :3], (tr.losses(y, probs[0]) + tr.losses(y, probs[1])) / 2
    )
    assert z.shape[0] == len(y)
    assert not np.allclose(z[:, :3], tr.losses(y, np.mean(probs, axis=0)))
    ids = [trial_id(i, "zheng", j) for i in range(5) for j in (10, 41, 97)]
    assert len(set(ids)) == 15
    case = np.repeat(np.arange(500), 22)
    cell = np.repeat(np.arange(100), 5)
    exam = np.arange(500)
    train = np.arange(0, 500, 5)
    ok, cid, strata = sensitivity(case, cell, exam, train)
    assert ok.sum() == 8800
    assert len(np.unique(cid)) == 400
    assert np.array_equal(np.bincount(strata), np.repeat(4, 100))
    with pytest.raises(ValueError):
        sensitivity(case, cell, exam, np.arange(100))


def test_synthetic_grid_through_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """完整跑通五折合并和多组配对。模拟与临床使用相同类条件分布。"""
    import json

    from checks import transfer_grid as grid

    rng = np.random.default_rng(342)
    x = rng.dirichlet(np.ones(11), 11)
    x = x + np.eye(11)
    x /= x.sum(axis=1, keepdims=True)
    y = np.repeat(np.arange(11), 3)
    ys = np.tile(np.repeat(np.arange(11), 2), 100)
    fake = tmp_path / "fake"
    fake.mkdir()
    monkeypatch.setattr(grid, "BASE", fake)
    monkeypatch.setattr(grid, "FAMILIES", ("single-cnn",))
    monkeypatch.setattr(grid, "seeds", lambda method: (10,))
    monkeypatch.setattr(grid, "fixed_references", lambda *args: {})
    np.savez(fake / "clinical.npz", test_y=y, dev_y=np.arange(68) % 11)
    tags = []
    for f in range(5):
        ident = trial_id(f, "single-cnn", 10)
        tags.append(ident)
        np.savez(
            tmp_path / f"bank{f}.npz",
            case=np.repeat(np.arange(100), 22),
            cell=np.repeat(np.arange(20), 5),
            exam_idx=f * 100 + np.arange(100),
            train_idx=((f + 1) % 5) * 100 + np.arange(0, 100, 5),
            sim_y=ys,
        )
        np.savez(tmp_path / (ident + ".npz"), test=x[y], sim=x[ys])
        (tmp_path / (ident + ".json")).write_text(
            json.dumps({"fold": f, "beta": 0.5, "within": 0.5})
        )
    grid.summarize(tmp_path, tmp_path, tags)
    scores = json.loads((tmp_path / "results.json").read_text())
    assert scores["strict_n"] == 8800
    data = scores["methods"]["single-cnn"]
    assert data["primary"]["raw_gap"]["estimate"] == pytest.approx(0, abs=1e-10)
    assert data["primary"]["dominance"]["estimate"] == pytest.approx(0, abs=1e-10)
    assert data["arms"]["W"]["vs_raw"]["gain_S"]["estimate"] == pytest.approx(
        0, abs=1e-10
    )
    assert data["arms"]["T"]["vs_raw"]["hit_change"]["estimate"] == 0
    assert len(data["folds"]) == 5
