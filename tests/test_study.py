"""终考的单次打开、配对抽样和评分边界。只用临时目录与合成数据。"""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from percuss.anatomy.sites import PATCH_LEFT
from percuss.infer.calibrate import Calibration
from percuss.metrics.bootstrap import Sample
from percuss.study import exam, scoring
from percuss.study import files as artifacts
from percuss.study import history as attempts
from percuss.study.records import DIAGNOSIS, WAVES, labels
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


def test_attempt(tmp_path: Path) -> None:
    """并发第二次不能进入，失败须附改动，开始评分后不能重试。"""
    frozen = tmp_path / "frozen.json"
    artifacts.seal(frozen, {"commit": "demo"})
    path = attempts.attempt(tmp_path, "extract", "", frozen)
    with pytest.raises(ValueError):
        attempts.attempt(tmp_path, "extract", "再次", frozen)
    artifacts.stamp(path / "failed.json", reason="格式错误")
    with pytest.raises(ValueError):
        attempts.attempt(tmp_path, "extract", "", frozen)
    assert (
        attempts.attempt(tmp_path, "extract", "修复格式", frozen).name == "extract-002"
    )
    artifacts.stamp(tmp_path / "extracted.json")
    attempts.attempt(tmp_path, "score", "", frozen)
    artifacts.stamp(tmp_path / "scoring.json")
    for step in ("extract", "score"):
        with pytest.raises(ValueError, match="禁止"):
            attempts.attempt(tmp_path, step, "再次", frozen)


def test_exclusive_write(tmp_path: Path) -> None:
    """只读文件不覆盖，即便后来恢复为只读，内容变化仍能被发现。"""
    path = tmp_path / "test.json"
    digest = artifacts.seal(path, {"value": 1})
    artifacts.read_only(path, digest)
    with pytest.raises(FileExistsError):
        artifacts.seal(path, {})
    path.chmod(0o600)
    path.write_bytes(b"{}")
    path.chmod(0o400)
    with pytest.raises(ValueError):
        artifacts.read_only(path, digest)


def test_marks_precede_reads_and_survive_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """取心跳和读诊断表都要先写标记。即使评分中断，也不能重新进入。"""
    history = tmp_path / "study"
    history.mkdir()
    frozen = tmp_path / "frozen.json"
    digest = artifacts.seal(frozen, {"commit": "demo"})
    checks = {WAVES: "waves", DIAGNOSIS: "table"}
    visits = []

    def verify(path: Path, expected: dict[str, str]) -> None:
        """以模拟读取代替磁盘输入，核对每次尝试的开始时间和顺序。"""
        assert expected == checks
        name = path.name
        step = "extract" if name == WAVES else "score"
        number = visits.count(name) + 1
        assert (history / f"{step}-{number:03}/started.json").exists()
        assert not (history / "scoring.json").exists()
        visits.append(name)
        if number == 1:
            raise ValueError("校验失败")

    def interrupted(*args: object) -> None:
        """第一项成绩还没保存就中断，检查评分标记已经落盘。"""
        assert (history / "scoring.json").exists()
        raise RuntimeError("中断")

    monkeypatch.setattr(exam, "verify_source", verify)
    monkeypatch.setattr(exam, "extract", lambda *_: {"ids": np.array(["1"])})
    monkeypatch.setattr(exam, "diagnoses", lambda *_: {"site": np.array([1])})
    monkeypatch.setattr(exam, "predictions", interrupted)

    def invoke(step: str, note: str = "") -> None:
        """从冻结以后的入口调用，绝不接触正式目录。"""
        exam.open_step(
            tmp_path,
            step,
            note,
            frozen,
            [digest],
            checks,
            {"ids": np.array(["0"])},
            {},
            Calibration(0, 1, 1, np.ones(13)),
            True,
        )

    with pytest.raises(ValueError, match="校验失败"):
        invoke("extract")
    invoke("extract", "修复压缩包")
    assert visits == [WAVES] * 2
    with pytest.raises(ValueError, match="校验失败"):
        invoke("score")
    with pytest.raises(RuntimeError, match="中断"):
        invoke("score", "修复诊断表")
    assert not (history / "score-002/failed.json").exists()
    with pytest.raises(ValueError, match="禁止"):
        invoke("score", "重来")
    assert visits == [WAVES] * 2 + [DIAGNOSIS] * 2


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


def test_all_problems(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """一份坏表一次列全。编号和不认识的原文只进本次尝试的失败记录。"""
    history = tmp_path / "study"
    history.mkdir()
    frozen = tmp_path / "frozen.json"
    digest = artifacts.seal(frozen, {"commit": "demo"})
    sample = {"ids": np.array(["91919", "88888", "77777"])}
    target = attempts.attempt(history, "extract", "", frozen)
    attempts.save_beats(history, target, sample, None)
    rows = [
        {"HospitalID": "91919", "LeftRight": "", "Sublocation": "陌生写法"},
        {"HospitalID": "88888", "LeftRight": "Left", "Sublocation": "LC"},
        {"HospitalID": "88888", "LeftRight": "Left", "Sublocation": "陌生写法"},
    ]
    monkeypatch.setattr(exam, "verify_source", lambda *_: None)
    monkeypatch.setattr(exam, "diagnoses", lambda _, ids: labels(rows, ids))
    with pytest.raises(ValueError, match="部位未知 2 处") as raised:
        exam.open_step(
            tmp_path,
            "score",
            "",
            frozen,
            [digest],
            {},
            {},
            {},
            Calibration(0, 1, 1, np.ones(13)),
            True,
        )
    assert all(k not in str(raised.value) for k in [*sample["ids"], "陌生写法"])
    failure = json.loads((history / "score-001/failed.json").read_text())
    assert len(failure["details"]) == 6
    assert {r["id"] for r in failure["details"]} == set(sample["ids"])
    assert not (history / "scoring.json").exists()


def test_refreeze_and_reextract(tmp_path: Path) -> None:
    """换提交后可以沿用旧心跳，也可以明示重取。按人去重，把旧心跳留在原目录。"""
    history = tmp_path / "study"
    history.mkdir()
    frozen = tmp_path / "frozen.json"
    first = tmp_path / "initial.json"
    artifacts.seal(first, {"commit": "a"})
    original = artifacts.seal(frozen, {"commit": "a"})
    hashes = attempts.archive(history, frozen, first)
    old = {
        "ids": np.array(["1", "2", "3"]),
        "x": np.zeros((3, 16, 40)),
        "has_pvc": np.ones(3, bool),
        "has_sinus": np.ones(3, bool),
    }
    attempt = attempts.attempt(history, "extract", "", frozen)
    attempts.save_beats(history, attempt, old, None)
    with pytest.raises(ValueError, match="retry-note"):
        attempts.refreeze(history, frozen, hashes, {"commit": "b"}, " ")
    attempts.refreeze(history, frozen, hashes, {"commit": "b"}, "修改分拍")
    new_hashes = attempts.archive(history, frozen, first)
    assert new_hashes == [original, artifacts.sha(frozen)]
    with pytest.raises(ValueError, match="retry-note"):
        attempts.attempt(history, "reextract", " ", frozen)
    previous = attempts.previous_beats(history, new_hashes)
    new = {k: v.copy() for k, v in old.items()}
    new["x"][0] = 1
    new["has_sinus"][:2] = False
    second = attempts.attempt(history, "reextract", "修正分拍", frozen)
    attempts.save_beats(history, second, new, previous)
    record, data = attempts.previous_beats(history, new_hashes)
    assert record["changed_people"] == 2
    assert np.array_equal(data["x"], new["x"])
    artifacts.read_only(attempt / "beats.npz", record["previous_sha256"])
    assert record["frozen_sha256"] == artifacts.sha(second / "frozen.json")
    assert artifacts.sha(attempt / "frozen.json") == original
    artifacts.stamp(history / "scoring.json")
    with pytest.raises(ValueError, match="禁止"):
        attempts.refreeze(history, frozen, new_hashes, {"commit": "c"}, "再次更改")
    for step in ("extract", "reextract", "score"):
        with pytest.raises(ValueError, match="禁止"):
            attempts.attempt(history, step, "再试", frozen)


def test_bad_waves(tmp_path: Path) -> None:
    """空文件触发的第三方警告也可能带编号。每份坏记录都必须留下私有明细。"""
    import warnings
    from zipfile import ZipFile

    from percuss.study.records import LEADS, Problems, extract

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
        extract(path, np.array([], dtype=str), False)
    assert not leaked and "9999" not in str(error.value)
    assert {row["id"] for row in error.value.details if "id" in row} == {
        "999911",
        "999922",
        "999933",
        "999944",
    }
    assert "记录缺数值 1 处" in str(error.value)
    assert "导联缺失或名称异常 1 处" in str(error.value)


def test_refreeze_pins_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """只用临时文件模拟换提交。换模型、拟合记录、校准文件都不能重新冻结。"""
    demo = tmp_path / "rehearsal"
    clone = demo / "clone"
    fit_dir = demo / "fit"
    for path in (clone / "study", demo / "locked", fit_dir, tmp_path / "otva/pilot"):
        path.mkdir(parents=True)
    monkeypatch.chdir(clone)
    raw = tmp_path / "otva/pilot/123.csv"
    model = tmp_path / "seed"
    train = fit_dir / "train.npz"
    calibration = fit_dir / "calibration.npz"
    sources = demo / "sources.json"
    artifacts.seal(sources, {WAVES: "fake", DIAGNOSIS: "fake"})
    script = Path("checks/check.py")
    script.parent.mkdir()
    script.write_text("pass")
    files = [raw, model, train, calibration]
    for f in [*files, Path("uv.lock"), Path("pyproject.toml")]:
        f.write_bytes(b"original")
    monkeypatch.setattr(exam, "pilot_table", lambda _: [{"HospitalID": "123"}])
    monkeypatch.setattr(exam, "partition", lambda _: ["123"])
    monkeypatch.setattr(exam, "model_files", lambda _: {"seeds": [model]})
    monkeypatch.setattr(exam, "freeze_fit", lambda *_: None)
    monkeypatch.setattr(
        exam, "checkout", lambda freezing: ("a" if freezing else "b") * 40
    )
    exam.run("freeze", tmp_path, tmp_path, True, "")
    frozen = Path("study/frozen.json")
    assert json.loads(frozen.read_text())["source_sha256"][
        str(script)
    ] == artifacts.sha(script)
    first = artifacts.sha(frozen)
    for f in files:
        f.write_bytes(b"changed")
        with pytest.raises(ValueError, match="首次冻结"):
            exam.run("refreeze", tmp_path, tmp_path, True, "解析修正")
        assert artifacts.sha(frozen) == first
        f.write_bytes(b"original")
    exam.run("refreeze", tmp_path, tmp_path, True, "解析修正")
    latest = json.loads(frozen.read_text())
    assert latest["replaces_sha256"] == first
    assert latest["commit"] == "b" * 40 and latest["fit_commit"] == "a" * 40
    artifacts.read_only(demo / "locked/study/frozen-001.json", first)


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
