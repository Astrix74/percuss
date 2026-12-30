"""用模拟记录和公开汇总独立核对部位比较，不读取真人留档。"""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from checks import pairs
from percuss.anatomy.sites import DETAILED, NAMES, PATCH_SITE
from percuss.infer.bundle import MODEL
from percuss.infer.calibrate import Calibration


def wins(prob: np.ndarray, labels: np.ndarray, a: int, b: int) -> np.ndarray:
    """直接比较所有跨部位组合的概率比，相等时两方各得半分。"""
    ratio = prob[:, a] / prob[:, b]
    x, y = ratio[labels == a, None], ratio[labels == b]
    return (x > y) + 0.5 * (x == y)


def site_prob(raw: np.ndarray) -> np.ndarray:
    """用分块编号逐个部位求和，独立于发布脚本的矩阵乘法。"""
    with np.load(MODEL / "calibration.npz") as z:
        pred = Calibration(
            z["intercept"], z["slope"], z["temperature"], z["weights"]
        ).apply(raw)
    return np.column_stack([pred[:, PATCH_SITE == i].sum(axis=1) for i in range(15)])


def test_pairs_ranking() -> None:
    """其他部位不参与比较，并列计半分，任意部位整体换权重不影响排名。"""
    rng = np.random.default_rng(39)
    labels = np.arange(120) % 3
    prob = rng.random((120, 3))
    prob[1] = prob[0]
    expected = wins(prob, labels, 0, 1).mean()
    assert pairs.auc(prob, labels, 0, 1).item() == pytest.approx(expected)
    for _ in range(10):
        scaled = prob * rng.uniform(0.001, 500, 3)
        assert pairs.auc(scaled, labels, 0, 1).item() == pytest.approx(expected)


def test_pairs_people(tmp_path: Path, monkeypatch) -> None:
    """用假的真人记录核对缺拍、十人边界、先平均再校准以及两千次分层重抽。"""
    labels = np.repeat([0, 6, 7], [11, 15, 10])
    pvc = np.ones(len(labels), bool)
    sinus = pvc.copy()
    pvc[0] = False
    sinus[-1] = False
    rng = np.random.default_rng(13)
    seeds = rng.dirichlet(np.full(48, 0.22), size=(len(labels), 5)).astype(np.float32)
    x = np.arange(len(labels))
    rows = {"x": x, "has_pvc": pvc, "has_sinus": sinus, "site": labels}
    monkeypatch.setattr(pairs, "people", lambda *_: rows)
    monkeypatch.setattr(pairs, "predict", lambda path, x: seeds[x, int(path.stem[-1])])
    target = tmp_path / "pairs.json"
    monkeypatch.setattr(pairs, "OUTPUT", target)
    monkeypatch.setattr(
        pairs,
        "simulations",
        lambda _root, sites: {p: 0.85 for p in combinations(sites, 2)},
    )
    monkeypatch.setattr(sys, "argv", ["pairs", "--archive", "a", "--diagnosis", "b"])
    pairs.main()
    data = json.loads(target.read_text())
    assert data["sites"] == ["LCC", "AC"]
    assert data["people"] == {
        NAMES[i]: {0: 10, 6: 15, 7: 9}.get(i, 0) for i in DETAILED
    }
    prob = site_prob(seeds[1:-1].mean(axis=1, dtype=float))
    scores = wins(prob, labels[1:-1], 0, 6)
    rng = np.random.default_rng(0)
    pos = rng.integers(0, 10, (2000, 10))
    neg = rng.integers(0, 15, (2000, 15))
    samples = scores[pos[:, :, None], neg[:, None, :]].mean(axis=(1, 2))
    low, high = np.percentile(samples, [2.5, 97.5])
    assert data["pairs"] == [
        {
            "a": "LCC",
            "b": "AC",
            "real": round(float(scores.mean()), 4),
            "low": round(float(low), 4),
            "high": round(float(high), 4),
            "simulated": 0.85,
        }
    ]
    monkeypatch.setattr(sys, "argv", ["pairs"])
    monkeypatch.setattr(
        pairs,
        "simulations",
        lambda _root, sites: {p: 0.91 for p in combinations(sites, 2)},
    )
    data["pairs"][0]["simulated"] = 0.91
    data["groups"][0]["simulated"] = 0.91
    pairs.main()
    assert json.loads(target.read_text()) == data


@pytest.mark.realdata
def test_pairs_folds(tmp_path: Path) -> None:
    """从五份模拟考试独立重算每对的五个 AUC，调换折号时拒绝错误的留出组。"""
    data = json.loads(pairs.OUTPUT.read_text())
    results = []
    for i in range(5):
        path = pairs.TRAIN / f"fold-{i}" / "exam.npz"
        with np.load(path) as z:
            assert all(int(h[2:]) % 5 == i for h in z["heart"])
            assert (z["torso"] % 5 == i).all() and (z["torso"] != 0).all()
            assert not np.intersect1d(z["training"], z["exam"]).size
            prob = site_prob(z["probability"])
            labels = PATCH_SITE[z["labels"]]
        results.append(
            [
                wins(prob, labels, NAMES.index(row["a"]), NAMES.index(row["b"])).mean()
                for row in data["pairs"]
            ]
        )
    expected = [round(float(x), 4) for x in np.mean(results, axis=0)]
    assert expected == [row["simulated"] for row in data["pairs"]]
    assert pairs.generate(data, pairs.TRAIN) == data
    for i in range(5):
        (tmp_path / f"fold-{i}").symlink_to(
            (pairs.TRAIN / f"fold-{(i + 1) % 5}").resolve(), target_is_directory=True
        )
    with pytest.raises(ValueError, match="分组"):
        pairs.simulations(tmp_path, data["sites"])


def test_pairs_publication(tmp_path: Path, monkeypatch) -> None:
    """两页内嵌各自的汇总，写入前拒绝逐人概率、额外编号和嵌套数组。"""
    data = json.loads(pairs.OUTPUT.read_text())
    pairs.validate(data)
    assert sum(data["people"].values()) == 202
    assert data["sites"] == [
        NAMES[i] for i in DETAILED if data["people"][NAMES[i]] >= 10
    ]
    assert len(data["pairs"]) == 28
    for name in ("report.html", "explore.html"):
        raw = (
            (Path(__file__).resolve().parents[1] / "src/percuss/viewer" / name)
            .read_text()
            .split('id="pair-data">')[1]
            .split("</script>")[0]
        )
        expected = (
            data if name == "explore.html" else json.loads(pairs.PACKAGE.read_text())
        )
        pairs.validate(expected, package=name == "report.html")
        assert expected["people"] == data["people"]
        assert json.loads(raw) == expected
    target = tmp_path / "pairs.json"
    monkeypatch.setattr(pairs, "OUTPUT", target)
    monkeypatch.setattr(sys, "argv", ["pairs"])
    monkeypatch.setattr(pairs, "generate", lambda source, root: source)
    for parent, key in [
        (data, "ids"),
        (data["people"], "AC"),
        (data["pairs"][0], "real"),
        (data["pairs"][1], "labels"),
        (data["groups"][0], "count"),
    ]:
        with monkeypatch.context() as edit:
            edit.setitem(parent, key, [1, 2])
            original = json.dumps(data)
            target.write_text(original)
            with pytest.raises(ValueError):
                pairs.main()
            assert target.read_text() == original


def test_pairs_groups() -> None:
    """按两侧的部位名称拆分全部点对，独立核对每组数量和两个中位数。"""
    data = json.loads(pairs.OUTPUT.read_text())
    left = {"LCC", "AMC"}
    for group, (count, n) in zip(
        data["groups"], [(12, 1), (1, 2), (15, 0)], strict=True
    ):
        rows = [r for r in data["pairs"] if len({r["a"], r["b"]} & left) == n]
        assert group["count"] == len(rows) == count
        for key in ("simulated", "real"):
            assert group[key] == round(float(np.median([r[key] for r in rows])), 4)


def test_package_frequency() -> None:
    """留出人数越多时训练频率越低，但同一个外折内的预测始终并列。"""
    labels = np.repeat(np.arange(3), 15)
    fold = np.array(
        [np.random.default_rng(i).permutation(len(labels)) % 5 for i in range(5)]
    )
    prob = np.empty((5, len(labels), 3))
    for r, split in enumerate(fold):
        for i in range(5):
            counts = np.bincount(labels[split != i], minlength=3)
            prob[r, split == i] = counts / counts.sum()
    assert np.mean([wins(p, labels, 0, 1) for p in prob]) < 0.5
    rows = pairs.comparisons(prob, labels, fold)["pairs"]
    assert len(rows) == 3
    for row in rows:
        assert row["real"] == row["low"] == row["high"] == 0.5


def test_package_auc() -> None:
    """第一种分法四对中排对三对，第二种两对中并列一对、排错一对。"""
    labels = np.array([0, 0, 1, 1])
    fold = np.array([[0, 0, 0, 0], [0, 1, 0, 1]])
    p = np.array([[0.8, 0.4, 0.3, 0.5], [0.6, 0.2, 0.6, 0.3]])
    prob = np.stack([p, 1 - p], axis=-1)
    counts = pairs.stratified_counts(labels, [0, 1], np.random.default_rng(0))
    actual = pairs.within_auc(prob, labels, 0, 1, fold, counts)
    assert actual[0] == pytest.approx(3.5 / 6)
    # 两次分法共用重抽样本。对角人对各比较两次，另外两对各比较一次。
    a, b = np.random.default_rng(0).integers(2, size=(2, 2000, 2))
    index = (a[:, :, None], b[:, None, :])
    correct = np.array([[1.5, 1], [1, 0]])[index].sum((1, 2))
    total = np.array([[2, 1], [1, 2]])[index].sum((1, 2))
    np.testing.assert_allclose(actual[1:], correct / total)
