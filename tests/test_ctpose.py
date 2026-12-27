"""用合成数据检查 CT 朝向、方向窗和试验组对照的计算。"""

from dataclasses import astuple
from pathlib import Path

import numpy as np

from percuss.anatomy.patient import Pose, draw


def test_typical_angles_and_draw_order() -> None:
    """取整后的角度范围决定典型姿势，其余九项和后续随机序列均须保持原样。"""
    lower = np.array([-20, -32, -15, -15, -20, 18, 0.6, 0.36, 1.5, 0.4, 12, 0])
    upper = np.array([20, 2, 25, 15, 15, 52, 0.85, 0.48, 2.6, 0.6, 28, 0.35])
    lo, hi = np.array([-26, -19, -9]), np.array([-5, 6, 16])
    np.testing.assert_array_equal(astuple(Pose())[:3], (lo + hi) / 2)
    old, new, reference = (np.random.default_rng(20261227) for _ in range(3))
    for _ in range(20):
        previous = old.uniform(lower, upper)
        pose, tissue = draw(new)
        values = np.array(astuple(pose) + astuple(tissue))
        np.testing.assert_array_equal(values[3:], previous[3:])
        np.testing.assert_array_equal(
            values, reference.uniform(np.r_[lo, lower[3:]], np.r_[hi, upper[3:]])
        )
        np.testing.assert_array_equal(old.normal(size=(9, 3)), new.normal(size=(9, 3)))
        reference.normal(size=(9, 3))


def test_late_v1_negative() -> None:
    """让 V1 只在最后三十毫秒转负，旧窗应漏掉这一段而能量对齐窗能看到。"""
    from percuss.signal.prepare import prepare, qrs_area

    ecg = np.zeros((12, 260))
    ecg[6, 115:170] = 0.1
    ecg[6, 170:200] = -1
    assert ecg[6, 30:170].sum() > 0
    assert qrs_area(prepare(ecg).signal)[2] < 0


def test_v2_withheld_label() -> None:
    """只翻转留出者的真假标签，其本人的留一概率必须逐值不变。"""
    from study.v2 import v2_fraction, v2_probabilities

    waves = np.zeros((12, 8, 40))
    peaks = np.linspace(0.02, 0.95, len(waves))
    waves[:, 3, 11] = peaks
    waves[:, 3, 18] = peaks - 1
    waves[:, 2, 11] = 9
    raw = v2_fraction(waves)
    np.testing.assert_allclose(raw, peaks)
    left = np.arange(len(waves)) >= 6
    baseline = v2_probabilities(raw, left)
    assert baseline[0] < baseline[-1]
    for i in range(len(left)):
        changed = left.copy()
        changed[i] = ~changed[i]
        alternative = v2_probabilities(raw, changed)
        assert baseline[i] == alternative[i]
        assert np.any(alternative != baseline)


def test_paired_auc_with_ties() -> None:
    """在含重复病人与并列分数的重抽样本上用逐次排序复核加权 AUC 差。"""
    from sklearn.metrics import roc_auc_score

    from percuss.infer.calibrate import paired_auc_interval, paired_samples

    y = np.arange(16) % 3 == 0
    model = np.arange(16) % 4
    other = np.arange(16) % 5
    samples = paired_samples(y, 60)
    delta = [
        np.asarray(roc_auc_score(y[i], model[i])).item()
        - np.asarray(roc_auc_score(y[i], other[i])).item()
        for i in samples
    ]
    np.testing.assert_allclose(
        paired_auc_interval(y, model, other, samples),
        np.quantile(delta, [0.025, 0.975]),
    )


def test_exam_noise() -> None:
    """互考沿用原有考试噪声。同折两种模型的早搏相同，仅早搏模型的其余通道全零。"""
    from percuss.infer.training import exam_inputs

    x = np.ones((2, 40, 16, 40), dtype=np.float32)
    old = np.random.default_rng([1, 3]).normal(0, 0.12, (80, 16, 40)).astype(np.float32)
    paired = exam_inputs(x, 3, True)
    control = exam_inputs(x, 3, False)
    np.testing.assert_array_equal(paired, 1 + old)
    np.testing.assert_array_equal(control[:, :8], paired[:, :8])
    assert np.all(control[:, 8:] == 0)


def test_window_is_descriptive_only(tmp_path: Path) -> None:
    """两个方向窗一过一败时，只能由能量对齐窗决定是否通过。"""
    from study.report import Check, report

    row = Check("右室流出道 V1 向下", 0.91, "≥", 0.90, "%", old_window=0.75)
    assert report("physics", tmp_path, [row])
    assert "75.00%" in (tmp_path / "check/physics.json").read_text()
    assert not Check("右室流出道 V1 向下", 0.75, "≥", 0.90, "%", old_window=0.91).passed


def test_cross_exam(tmp_path: Path) -> None:
    """用两份合成试题和两套权重检查互考的行列，并拒绝起点不配对的比较。"""
    import pytest
    import torch
    from safetensors.torch import save_file

    from percuss.infer.network import network, probabilities
    from percuss.infer.training import exam_inputs
    from percuss.physics.simulation import PHYSICS_VERSION
    from percuss.run import save
    from study.cross_exam import PREVIOUS, compare_fold

    torch.set_num_threads(1)
    rng = np.random.default_rng(3)
    centers = rng.normal(size=(48, 3))
    labels = np.arange(40)
    exam = np.array([9])
    directories = [tmp_path / name / "train" for name in (PREVIOUS, PHYSICS_VERSION)]
    inputs = []
    models = []
    for i, directory in enumerate(directories):
        folder = directory / "fold-0"
        folder.mkdir(parents=True)
        beats = rng.normal(size=(40, 8, 40)).astype(np.float32)
        sinus = rng.normal(size=(8, 40)).astype(np.float32)
        heart, torso = np.array("ct05"), np.array(5)
        save(
            directory.parent / "people/9.npz",
            ectopic=beats,
            sinus=sinus,
            site=labels,
            source=labels,
            position=centers[labels],
            heart=heart,
            torso=torso,
        )
        torch.manual_seed(i)
        model = network().eval()
        models.append(model)
        save_file(model.state_dict(), str(folder / "fold-0.safetensors"))
        rows = np.concatenate((beats, np.broadcast_to(sinus, beats.shape)), axis=1)
        inputs.append(rows)
        save(
            folder / "exam.npz",
            physics_version=np.array(directory.parent.name),
            use_sinus=np.array(i == 0),
            heart=heart[None],
            torso=torso[None],
            centers=centers,
            labels=labels,
            exam=exam,
            training=np.array([1]),
            position=centers[labels],
            probability=probabilities(model, exam_inputs(rows, 0, i == 0)),
        )
    results = compare_fold(directories[0], directories[1], 0)
    assert set(results) == {"old_on_old", "old_on_new", "new_on_old", "new_on_new"}
    for key, i, j in (("old_on_new", 0, 1), ("new_on_old", 1, 0)):
        predicted = probabilities(models[i], exam_inputs(inputs[j], 0, i == 0))
        expected = np.linalg.norm(
            centers[predicted.argmax(1)] - centers[labels], axis=1
        )
        np.testing.assert_array_equal(results[key][0], expected)
    file = directories[1] / "fold-0/exam.npz"
    with np.load(file, allow_pickle=False) as data:
        fields = dict(data)
    fields["position"] += 0.1
    save(file, **fields)
    with pytest.raises(ValueError, match="position"):
        compare_fold(directories[0], directories[1], 0)


def test_blocked_inference(tmp_path: Path, monkeypatch) -> None:
    """物理未通过时不得建库或读旧模型，倒推验收表应显示未运行。"""
    import importlib
    import json

    import pytest

    from percuss.infer.library import PhysicsFailed, build
    from percuss.physics.simulation import PHYSICS_VERSION
    from percuss.run import write_json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "study"))
    inference = importlib.import_module("inference")
    write_json(
        tmp_path / "check/physics.json",
        {"physics_version": PHYSICS_VERSION, "eligible": False},
    )
    with pytest.raises(PhysicsFailed):
        build(tmp_path, tmp_path, 4500, 1)
    assert not inference.inference(tmp_path, tmp_path, {})
    result = json.loads((tmp_path / "check/inference.json").read_text())
    assert result["skipped"] and not result["passed"]
    assert len(result["checks"]) == result["table"].count("未运行") == 5
    assert all(r["actual"] is None and r["passed"] is None for r in result["checks"])
