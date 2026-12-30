"""真人记录的核对、配对抽样和评分边界。只用临时目录与合成数据。"""

from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from percuss.anatomy.sites import PATCH_LEFT
from percuss.infer.calibrate import Calibration
from percuss.metrics.bootstrap import Sample
from percuss.study import scoring
from percuss.study.records import Problems, labels
from percuss.study.scoring import binary_sample, confident, site_metrics, wall_ratio


def test_paired_auc() -> None:
    """独立逐次抽样复算并列的得分，含丢弃单一类别的情况。"""
    y = np.array([False, True, False, False])
    p = np.array([0.3, 0.3, 0.1, 0.4])
    sample = binary_sample(y)
    rng = np.random.default_rng(0)
    rows = [np.arange(4)]
    while len(rows) < 21:
        i = rng.integers(0, 4, 4)
        if y[i].any() and not y[i].all():
            rows.append(i)
    np.testing.assert_allclose(
        sample.auc(y, p)[:21], [roc_auc_score(y[i], p[i]) for i in rows]
    )
    assert sample.counts.shape == (2001, 4)


def test_ties() -> None:
    """累计恰到 0.8 即止。同概率按编号，取半人数向上取整。"""
    sample = Sample(np.ones((1, 1)), np.array([0]))
    p = np.array([[0.4, 0.4, 0.2] + [0.0] * 8])
    result = site_metrics(sample, np.array([2]), p)
    assert (
        result["coverage"][0] == 0 and result["size"][0] == 2 and result["top3"][0] == 1
    )
    out = confident(np.array([True, False, True]), np.array([0.8, 0.8, 0.8]))
    assert out["left"]["n"] == 1 and out["right"]["correct"] == 0
    assert out["right"]["always_right_correct"] == 1
    np.testing.assert_allclose(wall_ratio(np.ones((1, 48)) / 48), 5 / 13)


def test_label_validation() -> None:
    """空部位允许参与左右，未知、缺失、重复、侧别冲突都拒绝。"""
    ids = np.array(["1"])
    row = {"HospitalID": "1", "LeftRight": "Left", "Sublocation": ""}
    assert labels([row], ids)["site"][0] == -1
    for data in (
        [],
        [row, row],
        [dict(row, Sublocation="LCC-RCC???")],
        [dict(row, Sublocation="AC")],
    ):
        with pytest.raises(ValueError):
            labels(data, ids)


def test_control_coefficients() -> None:
    """存回原尺度的系数应直接复现标准化后的概率，常数列也应可用。"""
    from scipy.special import expit

    from percuss.study.scoring import logistic

    rng = np.random.default_rng(0)
    x = rng.normal(size=(16, 4)) + 3
    x[:, 2] = 1
    y = x[:, 0] > 3
    p, v = logistic(x, y, x, 0.1)
    np.testing.assert_allclose(p, expit(v[0] + x @ v[1:]), atol=1e-12)


def test_recalibration() -> None:
    """几乎完全分开的十人样本也要满足惩罚对数似然的一阶条件。"""
    from scipy.special import expit, logit

    from percuss.study.scoring import recalibrate

    x = np.array([-6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    y = x >= 1
    p = recalibrate(expit(x), y, expit(x))
    slope = logit(p[7]) - logit(p[6])
    assert abs((p - y).sum()) < 1e-6
    assert abs((p - y) @ x + 0.001 * slope) < 1e-6


def test_all_problems() -> None:
    """一份坏表一次列全。公开的错误只有类别和数量，编号和原文只在明细里。"""
    ids = np.array(["91919", "88888", "77777"])
    rows = [
        {"HospitalID": "91919", "LeftRight": "", "Sublocation": "陌生写法"},
        {"HospitalID": "88888", "LeftRight": "Left", "Sublocation": "LC"},
        {"HospitalID": "88888", "LeftRight": "Left", "Sublocation": "陌生写法"},
    ]
    with pytest.raises(Problems, match="部位未知 2 处") as raised:
        labels(rows, ids)
    assert all(k not in str(raised.value) for k in [*ids, "陌生写法"])
    assert len(raised.value.details) == 6
    assert {row["id"] for row in raised.value.details} == set(ids)


def test_bad_waves(tmp_path: Path) -> None:
    """空文件触发的第三方警告也可能带编号。每份坏记录都必须留下私有明细。"""
    import warnings
    from zipfile import ZipFile

    from percuss.study.records import LEADS, extract

    path = tmp_path / "waves.zip"
    header = ",".join(LEADS) + "\n"
    with ZipFile(path, "x") as archive:
        archive.writestr("records/999911.csv", header)
        archive.writestr("records/999922.csv", "I,II\n1,2\n")
        archive.writestr(
            "records/999933.csv", header + "1," * 11 + "\n" + "1," * 11 + "1\n"
        )
        archive.writestr("records/999944.csv", header + "a\n")
    with (
        warnings.catch_warnings(record=True) as leaked,
        pytest.raises(Problems) as error,
    ):
        warnings.simplefilter("always")
        extract(path)
    assert not leaked and "9999" not in str(error.value)
    assert {row["id"] for row in error.value.details if "id" in row} == {
        "999911",
        "999922",
        "999933",
        "999944",
    }
    assert "记录缺数值 1 处" in str(error.value)
    assert "导联缺失或名称异常 1 处" in str(error.value)


def test_primary_and_sensitivity_cohorts(monkeypatch: pytest.MonkeyPatch) -> None:
    """交错安排缺失心跳的人，按预定名单独立计算两种评分的平均损失。"""
    rng = np.random.default_rng(42)

    def cohort(start: int, sites: list[int]) -> dict[str, np.ndarray]:
        """构造左右都有、外壁与间隔都有的评分输入。"""
        n = len(sites)
        return {
            "ids": np.arange(start, start + n),
            "x": rng.normal(size=(n, 16, 40)),
            "left": np.array(sites) < 6,
            "site": np.array(sites),
            "has_pvc": np.ones(n, bool),
            "has_sinus": np.ones(n, bool),
            "seeds": rng.dirichlet(np.ones(48), (n, 5)),
        }

    train = cohort(0, [0, 1, 6, 7] * 3)
    test = cohort(100, [6, 0, 1, 7, 0, 6, 1, 7])
    test["has_pvc"][[1, 5]] = False
    test["has_sinus"][[1, 3]] = False
    test["x"][[1, 5], :8] = 0
    test["x"][[1, 3], 8:] = 0
    test["seeds"][[1, 5]] = 0
    for k in scoring.TRAINING:
        test[k] = test["seeds"]
    # 学习曲线需要重复拟合数千次，和两份名单的评分无关。
    monkeypatch.setattr(scoring, "learning", lambda *_: {})
    report, individual = scoring.score(train, test, Calibration(0, 1, 1, np.ones(13)))
    complete = [0, 2, 4, 6, 7]
    np.testing.assert_array_equal(np.flatnonzero(individual["complete"]), complete)
    left = test["seeds"].mean(axis=1)[:, PATCH_LEFT].sum(axis=1)
    left[[1, 5]] = 0.5  # 缺早搏时采用拟合组左侧比例。
    loss = -np.log(np.where(test["left"], left, 1 - left))
    for key, people in (("primary", complete), ("sensitivity", list(range(8)))):
        result = report[key]
        assert result["n"] == len(people)
        assert result["methods"]["main"]["loss"]["estimate"] == pytest.approx(
            loss[people].mean()
        )
    assert set(report["training"]["methods"]) == set(scoring.TRAINING)
    for k in scoring.TRAINING:
        del test[k]
    alone, _ = scoring.score(train, test, Calibration(0, 1, 1, np.ones(13)))
    assert "training" not in alone and alone["primary"] == report["primary"]


def test_results_compare() -> None:
    """浮点数只容许末位误差，人数、结论和缺项必须逐项相等。"""
    from checks.published import compare

    published = {"auc": {"ci95": [0.9, 0.95]}, "n": 3, "note": "没有看出差别"}
    same = {"auc": {"ci95": [0.90005, 0.95]}, "n": 3, "note": "没有看出差别"}
    assert compare(published, same) == (4, [])
    changed = {"auc": {"ci95": [0.9002, 0.95]}, "n": 4}
    assert set(compare(published, changed)[1]) == {"/auc/ci95/0", "/n", "/note"}


def test_summary_types() -> None:
    """空容器、布尔结论和数字键不能在比较时丢掉。"""
    from checks.published import compare

    for a, b in [
        (True, 1),
        (0.0, False),
        (False, 0),
        ([], {}),
        ([1], {"0": 1}),
        (3, 3.0),
    ]:
        assert compare({"a": a}, {"a": b})[1]
    assert compare({"a": {}}, {})[1]


def test_empty_controls(tmp_path: Path) -> None:
    """空目录并不代表有可重放的训练方法。"""
    from checks.clinical.results import controls
    from percuss.audit.worlds import audit_root

    audit_root(tmp_path).mkdir(parents=True)
    assert controls(tmp_path) == {}


def test_archive_cohorts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """一次从两个原始文件读出按原顺序排列的互斥两组，忽略本地旧的提取结果。"""
    from zipfile import ZipFile

    from percuss.study import records

    raw = tmp_path / "waves.zip"
    keys = [str(i + 50000) for i in range(334)]
    pilot = tuple(keys[::4])
    with ZipFile(raw, "w") as z:
        for k in reversed(keys):
            z.writestr(k + ".csv", k)
    monkeypatch.setattr(records, "matches", lambda *_: True)
    monkeypatch.setattr(records, "pilot_ids", lambda: pilot[::-1])
    monkeypatch.setattr(
        records,
        "rows",
        lambda _: [
            {"HospitalID": k, "LeftRight": "Right", "Sublocation": "LC"} for k in keys
        ],
    )
    monkeypatch.setattr(
        records, "beats", lambda s: (np.zeros((16, 40)), int(s.read()) >= 50016, True)
    )
    train, test = records.cohorts(raw, tmp_path / "table.xlsx")
    assert tuple(train["ids"]) == pilot and len(test["ids"]) == 250
    assert not set(train["ids"]) & set(test["ids"])
    assert train["has_pvc"].sum() == 80
    assert list(tmp_path.iterdir()) == [raw]
    monkeypatch.setattr(records, "matches", lambda *_: False)
    with pytest.raises(records.SourceError):
        records.cohorts(raw, tmp_path / "table.xlsx")
