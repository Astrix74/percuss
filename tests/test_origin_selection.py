"""用已知答案检查内折挑选、并列次序、联合概率平均和外折隔离。"""

from pathlib import Path

import numpy as np
import pytest

from checks import origin
from checks.origin_models import Regression
from checks.origin_scores import REPEATS, collect, verify_previous
from checks.origin_selection import ORDER, choose, select_fold
from percuss.learn.data import Dataset, Labels, Waves
from percuss.learn.validation import folds, threshold
from percuss.run import save


def probabilities(y: Labels, p: np.ndarray) -> np.ndarray:
    """将指定概率分给真部位，余下十列平分余量。"""
    values = np.repeat(((1 - p) / 10)[:, None], 11, axis=1)
    values[np.arange(len(p)), y.site] = p
    return values


def test_selection_rule() -> None:
    """原始排名、平均后反超、未知部位、并列和被排除的随机对照均有明确答案。"""
    y = Labels(np.array([0, 1, 0]), np.array([0, 6, -1]))
    scores = {k: probabilities(y, np.array([0.2, 0.2, 0.99])) for k in reversed(ORDER)}
    scores["founder_random"] = probabilities(y, np.array([0.99, 0.99, 0.99]))
    assert choose(scores, y) == (("frequency", "yoshida"), "frequency")
    scores["candidate4"] = probabilities(y, np.array([0.8, 0.8, 0.01]))
    scores["linear"] = probabilities(y, np.array([0.6, 0.6, 0.99]))
    assert choose(scores, y) == (("candidate4", "linear"), "candidate4")
    scores["linear"] = probabilities(y, np.array([0.9, 0.1, 0.01]))
    scores["candidate4"] = probabilities(y, np.array([0.1, 0.9, 0.99]))
    assert choose(scores, y) == (("linear", "candidate4"), "candidate6")


@pytest.mark.parametrize("expected", ("linear", "candidate6"))
def test_selection_holdout(tmp_path: Path, expected: str) -> None:
    """翻转外折标签和试验组标签后，所选组合、最终方法、分界和预测逐位不变。"""
    site = np.arange(72) % 11
    test = np.arange(len(site)) >= 12
    y = Labels((site >= 5).astype(int), site)
    fold = next(folds(test, 1))
    rows = fold.train[fold.validation]
    inside = y.take(rows)
    values = {}
    for i, name in enumerate(ORDER):
        p = np.full(len(rows), 0.1)
        if name == "linear":
            p = (
                np.tile([0.9, 0.1], len(rows) // 2)
                if expected == "candidate6"
                else np.full(len(rows), 0.8)
            )
        if name == "candidate3":
            p = np.tile([0.1, 0.9], len(rows) // 2)
        val = probabilities(inside, p)
        outer = np.random.default_rng(i).dirichlet(np.ones(11), size=len(fold.test))
        values[name] = (val, outer)
        save(
            tmp_path / f"{name}.npz",
            rows=fold.test,
            validation_rows=rows,
            validation=val,
            prob=outer,
        )

    def run(target: Labels) -> tuple:
        """记录两个输出的完整字节，防止只比命中数。"""
        pair, winner = select_fold(tmp_path, fold, target)
        assert winner == expected and set(pair) == {"linear", "candidate3"}
        result = []
        for name in ("candidate6", "procedure"):
            with np.load(tmp_path / f"{name}.npz") as z:
                val, outer = [
                    (a + b) / 2
                    for a, b in zip(values["linear"], values["candidate3"], strict=True)
                ]
                if name == "procedure" and winner == "linear":
                    val, outer = values["linear"]
                np.testing.assert_array_equal(z["validation"], val)
                np.testing.assert_array_equal(z["prob"], outer)
                assert z["threshold"] == threshold(val[:, :5].sum(1), inside.side == 0)
                result.append(tuple(z[k].tobytes() for k in z.files))
        return pair, winner, result

    changed = y.take(np.arange(len(test)))
    mask = ~np.isin(np.arange(len(test)), rows)
    changed.side[mask] = 1 - y.side[mask]
    changed.site[mask] = np.where(changed.side[mask], 7, 1)
    assert run(y) == run(changed)


def test_resume_and_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """只补缺少的方法和外折，复核时连一个浮点数的末位变化也不能放过。"""
    site = np.arange(72) % 11
    y = Labels((site >= 5).astype(int), site)
    waves = Waves.single(np.zeros((len(site), 16, 40), dtype=np.float32))
    data = Dataset(waves, waves, y, np.arange(len(site)) >= 12, 0)
    origin.store(tmp_path / "data.npz", data)
    models = {"a": Regression(), "b": Regression()}
    monkeypatch.setattr(origin, "methods", lambda _: models)
    monkeypatch.setattr(origin, "additional", lambda *_: {})
    names = list(models)

    def resume() -> float:
        """在一个进程中执行同一批可续算任务。"""
        return origin.run_batch(tmp_path, tmp_path, names, 0, REPEATS, 1)

    assert resume() > 0
    folder = tmp_path / "folds"
    assert len(list(folder.glob("*/*.npz"))) == 50
    with np.load(folder / "0-0/a.npz") as z:
        fold = next(folds(data.test, 0))
        np.testing.assert_array_equal(z["validation_rows"], fold.train[fold.validation])
        assert z["validation"].shape == (len(fold.validation), 11)
    out = tmp_path / "predictions"
    for name in names:
        save(out / f"{name}.npz", **collect(tmp_path, "folds", data, name, REPEATS))
    keep = folder / "2-3/a.npz"
    before = keep.read_bytes()
    (folder / "2-3/b.npz").unlink()
    assert resume() > 0 and keep.read_bytes() == before
    assert resume() == 0
    verify_previous(tmp_path, out, data, names)
    values = collect(tmp_path, "folds", data, "b", REPEATS)
    values["site"][0, 0] = np.nextafter(values["site"][0, 0], 1)
    save(out / "b.npz", **values)
    with pytest.raises(ValueError, match="site"):
        verify_previous(tmp_path, out, data, names)
