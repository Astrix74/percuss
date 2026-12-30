"""用 uv run pytest tests/test_split_unit.py 核对分折、标签置换和两种准确率，不读取真人记录。"""

from pathlib import Path

import numpy as np
import pytest

from checks.origin.split_unit import Beats, accuracy, compare, control, evaluate
from percuss.infer.waves import Waves
from percuss.learn.data import Dataset, Labels
from percuss.run import save


def example() -> Beats:
    """试验组两人只有第一人知道部位，检验组两类各五人，每人三拍。"""
    labels = np.array([2, -1, *([0, 1] * 5)])
    test = np.arange(12) >= 2
    waves = np.zeros((36, 16, 125), np.float32)
    waves[:, :8] = 1
    waves[:, 8:] = 7
    data = Dataset(
        Waves.single(waves[::3]),
        Waves(waves, np.empty((36, 0)), np.arange(0, 37, 3)),
        Labels(np.zeros(12), labels),
        test,
        0,
    )
    return Beats.known(data)


def test_split_units() -> None:
    """按人分折时三拍必须一起留出，按拍时可以分开。两者都不留出试验组。"""
    beats = example()
    assert beats.x.shape == (33, 1000) and np.all(beats.x == 1)
    by_person = beats.folds(beats.labels, "person", 0)
    by_beat = beats.folds(beats.labels, "beat", 0)
    for split in (by_person, by_beat):
        assert np.all(split[:3] == -1)
        for site in (0, 1):
            selected = split[beats.labels[beats.person] == site]
            np.testing.assert_array_equal(np.bincount(selected), [3] * 5)
    assert np.all(np.ptp(by_person.reshape(-1, 3), axis=1) == 0)
    assert np.any(np.ptp(by_beat.reshape(-1, 3), axis=1) > 0)


def test_permute_people() -> None:
    """置换不跨试验组和检验组，每个人仍只有一个部位。"""
    beats = example()
    shuffled = beats.shuffled(7)
    assert shuffled[0] == 2
    np.testing.assert_array_equal(np.sort(shuffled[1:]), np.sort(beats.labels[1:]))
    assert np.any(shuffled != beats.labels)
    np.testing.assert_array_equal(shuffled, beats.shuffled(7))
    assert np.all(np.ptp(shuffled[beats.person].reshape(-1, 3), axis=1) == 0)


def test_person_and_beat_rates() -> None:
    """第一人一拍全对，第二人三拍答对一拍。整人抽两次后保留他的全部心搏。"""
    person = np.array([0, 1, 1, 1])
    counts = np.array([[1, 1], [2, 0], [0, 2]])
    hits = np.array([[1, 1, 0, 0], [1, 0, 1, 0]], bool)
    scores = accuracy(hits, person, counts)
    np.testing.assert_allclose(scores["per_person"], [2 / 3, 1, 1 / 3])
    np.testing.assert_allclose(scores["per_beat"], [1 / 2, 1, 1 / 3])
    rows = {"extra_trees_person": np.zeros_like(hits), "extra_trees_beat": hits}
    result = compare(rows, person, counts, "extra_trees")
    assert result["per_person"]["beat_minus_person"]["estimate"] == pytest.approx(2 / 3)
    assert result["per_beat"]["beat_minus_person"]["ci95"] == pytest.approx(
        [0.35, 59 / 60]
    )
    shuffled = control(rows, person)
    assert shuffled["per_beat"]["differences"] == [0.5, 0.5]
    assert shuffled["per_beat"]["beat"] == {"mean": 0.5, "range95": [0.5, 0.5]}
    assert shuffled["per_person"]["beat"]["mean"] == pytest.approx(2 / 3)
    assert shuffled["per_person"]["person"]["mean"] == 0


def test_beat_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """两套分折编号与心搏归属分开存，留出的每拍都有对应的命中记录。"""
    from sklearn.ensemble import ExtraTreesClassifier

    def tiny_trees(n_estimators: int, random_state: int) -> ExtraTreesClassifier:
        """只加速合成检查，并核实正式试验传入五百棵树。"""
        assert n_estimators == 500
        return ExtraTreesClassifier(n_estimators=1, random_state=random_state)

    monkeypatch.setattr("checks.origin.split_unit.ExtraTreesClassifier", tiny_trees)
    beats = example()
    results = evaluate(beats, 0, False)
    path = tmp_path / "observed.npz"
    save(path, person=beats.person[3:], **results)
    with np.load(path) as data:
        assert (
            data["person"].shape
            == data["fold_person"].shape
            == data["fold_beat"].shape
            == (30,)
        )
        for name in ("extra_trees", "logistic", "frequency"):
            assert data[f"{name}_person"].shape == data[f"{name}_beat"].shape == (30,)
