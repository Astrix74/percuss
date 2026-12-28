"""检查 V2 留一预测、两版互考和物理不合格时的停止条件。"""

from pathlib import Path

import numpy as np


def test_v2_withheld_label() -> None:
    """只翻转留出者的真假标签，其本人的留一概率必须逐值不变。"""
    from checks.v2 import v2_fraction, v2_probabilities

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


def test_cross_exam(tmp_path: Path) -> None:
    """用两份合成试题和两套权重检查互考的行列，并拒绝起点不配对的比较。"""
    import pytest
    import torch
    from safetensors.torch import save_file

    from checks.cross_exam import PREVIOUS, compare_fold
    from percuss.infer.folds import exam_inputs
    from percuss.infer.network import network, probabilities
    from percuss.run import save
    from percuss.simulate.batch import PHYSICS_VERSION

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

    from percuss.run import write_json
    from percuss.simulate.batch import PHYSICS_VERSION
    from percuss.simulate.library import PhysicsFailed, build

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "checks"))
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
