"""终考的单次打开、配对抽样和评分边界。只用临时目录与合成数据。"""

from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from percuss.audit.mismatch import Sample
from percuss.study import exam
from percuss.study.records import labels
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
    path = exam.attempt(tmp_path, "extract", "", "hash")
    with pytest.raises(ValueError):
        exam.attempt(tmp_path, "extract", "再次", "hash")
    exam.stamp(path / "failed.json", reason="格式错误")
    with pytest.raises(ValueError):
        exam.attempt(tmp_path, "extract", "", "hash")
    assert exam.attempt(tmp_path, "extract", "修复格式", "hash").name == "extract-002"
    exam.stamp(tmp_path / "extracted.json")
    exam.attempt(tmp_path, "score", "", "hash")
    exam.stamp(tmp_path / "scoring.json")
    for step in ("extract", "score"):
        with pytest.raises(ValueError, match="禁止"):
            exam.attempt(tmp_path, step, "再次", "hash")


def test_exclusive_write(tmp_path: Path) -> None:
    """只读文件不覆盖，即便后来恢复为只读，内容变化仍能被发现。"""
    path = tmp_path / "test.json"
    digest = exam.seal(path, {"value": 1})
    exam.read_only(path, digest)
    with pytest.raises(FileExistsError):
        exam.seal(path, {})
    path.chmod(0o600)
    path.write_bytes(b"{}")
    path.chmod(0o400)
    with pytest.raises(ValueError):
        exam.read_only(path, digest)


def test_marks_precede_reads_and_survive_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """取心跳和读诊断表都要先写标记。即使评分中断，也不能重新进入。"""
    history = tmp_path / "study"
    checks = {exam.WAVES: "waves", exam.DIAGNOSIS: "table"}
    visits = []

    def verify(path: Path, expected: dict[str, str]) -> None:
        """以模拟读取代替磁盘输入，核对每次尝试的开始时间和顺序。"""
        assert expected == checks
        name = path.name
        step = "extract" if name == exam.WAVES else "score"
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
            "frozen",
            checks,
            {"ids": np.array(["0"])},
            {},
            exam.Calibration(0, 1, 1, np.ones(13)),
            True,
        )

    with pytest.raises(ValueError, match="校验失败"):
        invoke("extract")
    invoke("extract", "修复压缩包")
    assert visits == [exam.WAVES] * 2
    with pytest.raises(ValueError, match="校验失败"):
        invoke("score")
    with pytest.raises(RuntimeError, match="中断"):
        invoke("score", "修复诊断表")
    assert not (history / "score-002/failed.json").exists()
    with pytest.raises(ValueError, match="禁止"):
        invoke("score", "重来")
    assert visits == [exam.WAVES] * 2 + [exam.DIAGNOSIS] * 2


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
