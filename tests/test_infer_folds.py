"""检查解剖留出、分块对齐和考试噪声。"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from percuss.anatomy.sites import (
    PATCH_SITE,
    fit_centers,
)
from percuss.infer.folds import split_cases
from percuss.infer.training import training_labels
from percuss.simulate.library import Library, assignments


def test_folds() -> None:
    """五百位考试病人均来自未见过的 CT 心脏及躯干。"""
    cases = assignments(3000)
    hearts = np.array([case.heart for case in cases])
    torsos = np.array([case.torso for case in cases])
    assert len(np.unique(hearts)) == 27 and len(np.unique(torsos)) == 26
    seen = []
    for fold in range(5):
        training, exam = split_cases(hearts, torsos, fold)
        assert set(hearts[training]).isdisjoint(hearts[exam])
        assert set(torsos[training]).isdisjoint(torsos[exam])
        assert len(set(hearts[exam])) == 4 and len(set(torsos[exam])) == 5
        assert (
            all(name.startswith("ct") for name in hearts[exam])
            and 0 not in torsos[exam]
        )
        seen.extend(exam.tolist())
    assert len(set(seen)) == 500 and (hearts[seen] == "ct20").sum() == 25
    expanded = assignments(4500)
    assert expanded[:3000] == cases
    hearts = np.array([case.heart for case in expanded])
    torsos = np.array([case.torso for case in expanded])
    for fold in range(5):
        training, exam = split_cases(hearts, torsos, fold)
        np.testing.assert_array_equal(exam, seen[fold * 100 : (fold + 1) * 100])
        assert set(hearts[training]).isdisjoint(hearts[exam])
        assert set(torsos[training]).isdisjoint(torsos[exam])


def test_rotated_heart(tmp_path: Path) -> None:
    """转动整颗合成心脏后，训练中心、考试位置和每个节点的分块都应不变。"""
    rng = np.random.default_rng(76)
    nodes = np.repeat(rng.normal(size=(48, 3)) * 30, 6, axis=0)
    nodes += rng.normal(size=nodes.shape) * 0.2
    site = np.repeat(PATCH_SITE, 6)
    marks = rng.normal(size=(5, 3)) * 12
    folder = tmp_path / "hearts"
    folder.mkdir()
    origins = []
    for name, rotation in (
        ("average", np.eye(3)),
        ("other", Rotation.random(rng=rng).as_matrix()),
    ):
        moved = nodes @ rotation.T
        valves = marks @ rotation.T
        np.savez(folder / f"{name}.npz", nodes=moved, marks=valves, site=site)
        origins.append(moved - valves[0])
    library = Library(
        np.empty(0),
        np.empty(0),
        np.stack(origins),
        np.stack([site, site]),
        np.array(["average", "other"]),
        np.array([0, 1]),
    )
    reference = fit_centers(nodes - marks[0], site)
    for index in (0, 1):
        centers, labels, positions = training_labels(
            tmp_path, library, np.array([index]), tmp_path / f"fold-{index}.npz"
        )
        np.testing.assert_array_equal(labels[0], labels[1])
        np.testing.assert_allclose(centers, reference, atol=1e-10)
        np.testing.assert_allclose(positions[1], nodes - marks[0], atol=1e-10)


def test_exam_noise() -> None:
    """互考沿用原有考试噪声。同折两种模型的早搏相同，仅早搏模型的其余通道全零。"""
    from percuss.infer.folds import exam_inputs

    x = np.ones((2, 40, 16, 40), dtype=np.float32)
    old = np.random.default_rng([1, 3]).normal(0, 0.12, (80, 16, 40)).astype(np.float32)
    paired = exam_inputs(x, 3, True)
    control = exam_inputs(x, 3, False)
    np.testing.assert_array_equal(paired, 1 + old)
    np.testing.assert_array_equal(control[:, :8], paired[:, :8])
    assert np.all(control[:, 8:] == 0)
