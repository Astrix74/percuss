"""用已知答案检查内折挑选、并列次序、联合概率平均和外折隔离。"""

from pathlib import Path

import numpy as np
import pytest

from checks.origin import run as origin
from checks.origin.models import Regression
from checks.origin.scores import REPEATS, collect, verify_previous
from checks.origin.selection import ORDER, PACKAGE, choose, select_fold
from percuss.infer.waves import Waves
from percuss.learn.data import Dataset, Labels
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
    assert PACKAGE == tuple("relative" if k == "candidate2" else k for k in ORDER)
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
@pytest.mark.parametrize("package", (False, True))
def test_selection_holdout(tmp_path: Path, expected: str, package: bool) -> None:
    """翻转外折标签和试验组标签后，所选组合、最终方法、分界和预测逐位不变。"""
    site = np.arange(72) % 11
    test = np.arange(len(site)) >= 12
    y = Labels((site >= 5).astype(int), site)
    fold = next(folds(test, 1))
    rows = fold.train[fold.validation]
    inside = y.take(rows)
    values = {}
    other = "relative" if package else "candidate2"
    for i, name in enumerate([*ORDER, "relative"]):
        p = np.full(len(rows), 0.1)
        if name == "linear":
            p = (
                np.tile([0.9, 0.1], len(rows) // 2)
                if expected == "candidate6"
                else np.full(len(rows), 0.8)
            )
        if name == other:
            p = np.tile([0.1, 0.9], len(rows) // 2)
        if name == ("candidate2" if package else "relative"):
            p = np.full(len(rows), 0.999)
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
        pair, winner = select_fold(tmp_path, fold, target, package=package)
        assert winner == expected and set(pair) == {"linear", other}
        result = []
        for name in (
            ("package_mean", "package") if package else ("candidate6", "procedure")
        ):
            with np.load(tmp_path / f"{name}.npz") as z:
                val, outer = [
                    (a + b) / 2
                    for a, b in zip(values["linear"], values[other], strict=True)
                ]
                if name in ("procedure", "package") and winner == "linear":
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


def sample() -> Dataset:
    """把相同波形和均匀轮换的部位标签交给续算与分派测试。"""
    site = np.arange(72) % 11
    y = Labels((site >= 5).astype(int), site)
    waves = Waves.single(np.zeros((len(site), 16, 40), dtype=np.float32))
    return Dataset(waves, waves, y, np.arange(len(site)) >= 12, 0)


def test_parallel_frequency(tmp_path: Path) -> None:
    """只计算人数对照，确认新进程能找到移动后的模块并与单进程逐折一致。"""
    data = sample()
    for jobs in (1, 2):
        root = tmp_path / str(jobs)
        origin.store(root / "data.npz", data)
        assert origin.run_batch(root, None, ["frequency"], 0, 1, jobs) > 0
        assert origin.run_batch(root, None, ["frequency"], 0, 1, jobs) == 0
    for i in range(5):
        file = f"folds/0-{i}/frequency.npz"
        with (
            np.load(tmp_path / "1" / file) as first,
            np.load(tmp_path / "2" / file) as second,
        ):
            for key in ("rows", "prob", "validation_rows", "validation", "threshold"):
                np.testing.assert_array_equal(first[key], second[key])


def test_resume_and_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """只补缺少的方法和外折，复核时连一个浮点数的末位变化也不能放过。"""
    data = sample()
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


def test_shuffle_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """三次只置换训练折的成对标签，测试独立运行、续算和汇总。"""
    from percuss.learn.validation import Fit, Fold, Neural

    data = sample()
    seen: dict[int, list[bytes]] = {}

    def fit(self: Neural, fold: Fold, shuffled: Labels) -> Fit:
        """每一轮都检查该折的标签总数和左右关系。"""
        np.testing.assert_array_equal(
            np.sort(shuffled.site), np.sort(data.labels.site[fold.train])
        )
        np.testing.assert_array_equal(shuffled.side, shuffled.site >= 5)
        seen.setdefault(fold.seed, []).append(shuffled.site.tobytes())
        return Fit(
            np.full((len(fold.validation), 11), 1 / 11),
            np.full((len(fold.test), 11), 1 / 11),
        )

    monkeypatch.setattr(Neural, "fit", fit)
    result = origin.shuffle_check(tmp_path, data, 1)
    assert result == origin.shuffle_check(tmp_path, data, 1)
    assert len(seen) == 5 and all(len(v) == len(set(v)) == 3 for v in seen.values())
    np.testing.assert_allclose(result["trials"], np.full(3, np.log(11)))
    assert result["mean"] == np.mean(result["trials"])
