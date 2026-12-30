"""独立评测的协议契约、手算反例和命令行闭环。"""

import json
from pathlib import Path

import numpy as np
import pytest


def test_history_lock() -> None:
    """参考文件必须同时锁定预测字节和分数，不允许用当前运行目录自签。"""
    from checks.bench_history import check_card, reference

    cards = reference()
    assert len(cards) == 6
    for name, card in cards.items():
        assert len(card["scores"]) == 20
        check_card(name, card, cards)
        with pytest.raises(ValueError):
            check_card(name, {**card, "sha256": "0" * 64}, cards)
        wrong = json.loads(json.dumps(card))
        wrong["scores"]["base"]["site_cover"]["estimate"] += 0.001
        with pytest.raises(ValueError):
            check_card(name, wrong, cards)


def test_scoring_rules() -> None:
    """平手判左，明确拒答仍留在分母，分数并列按半对计算。"""
    from percuss.bench.grading import grade

    y = np.array([0, 0, 1, 1])
    p = np.array([[0.5, 0.5], [0, 0], [0.5, 0.5], [0.1, 0.9]])
    a = grade("side", y, p, probability=True)
    assert a["correct"] == 2 and a["accuracy"] == 0.5
    assert a["answered"] == 3 and a["accuracy_answered"] == pytest.approx(2 / 3)
    assert a["balanced_accuracy"] == 0.5 and a["auc"] == 0.75
    assert a["log_loss"] == pytest.approx(-np.log(0.5 * 0.5 * 0.9) / 3)
    b = grade("side", y, np.eye(2)[y], probability=False)
    assert b["balanced_accuracy"] == 1 and "auc" not in b and "log_loss" not in b
    c = grade("side", y[:2], p[:2] * 0, probability=True)
    assert c["balanced_accuracy"] is c["auc"] is c["log_loss"] is None
    assert c["accuracy"] == 0 and c["accuracy_answered"] is None


def test_location_tasks() -> None:
    """相同的条件分布，在完整空间下可能得到相反的答案。"""
    from percuss.bench.grading import grade

    p = np.zeros((2, 15))
    p[0, :2] = [0.6, 0.4]
    p[1, [0, 1, 3]] = [0.006, 0.004, 0.99]
    r = grade("site15", np.array([0, 0]), p, probability=True)
    assert r["outside_top1"] == 1 and r["outside_mass"] == pytest.approx(0.495)
    assert r["accuracy"] == 0.5 and r["top3"] == 1 and r["coverage80"] == 0.5
    assert r["size80"] == 1.5
    centers = np.zeros((48, 3))
    centers[1] = [3, 4, 0]
    q = grade(
        "patch48",
        np.array([0, 1]),
        np.eye(48)[[1, 1]],
        probability=False,
        centers=centers,
        positions=np.array([[0, 0, 0], [3, 4, 0]]),
    )
    assert q["median_mm"] == q["mean_mm"] == 2.5


def test_paired_scores() -> None:
    """同一人的两个连续样本一对一错，按人重抽时每次差值相同。"""
    from percuss.bench.grading import paired

    y = np.zeros(4, dtype=int)
    a = np.eye(11)[[0, 1, 0, 1]]
    b = np.eye(11)[[1, 1, 1, 1]]
    result = paired("site11", y, a, b, np.array([0, 0, 1, 1]))
    assert result["ci95"] == [0.5, 0.5] and result["valid"] == 2000


def test_submission_contract(tmp_path: Path) -> None:
    """答卷只需试卷和标准库。异卷、缺题、重复、非法概率、来源冲突全部拒绝。"""
    import hashlib

    from percuss.bench.datasets import export
    from percuss.bench.exchange import create, evaluate

    out = tmp_path / "new"
    assert export(out, "side") == 48
    key = out / "private/key.json"
    raw = (out / "inputs.jsonl").read_bytes()
    manifest, *rows = [json.loads(x) for x in raw.splitlines()]
    assert all(
        set(row) == {"id", "x"} and np.shape(row["x"]) == (16, 40) for row in rows
    )
    header = {
        "protocol": manifest["protocol"],
        "task": "side",
        "model": "foreign",
        "version": "1",
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "training": "fixed",
        "clinical_use": [],
        "kind": "probability",
    }
    answers = [
        {"id": r["id"], "prediction": {"left": 0.5, "right": 0.5}}
        for r in reversed(rows)
    ]
    path = tmp_path / "model.jsonl"

    def save(items: list) -> None:
        """模拟独立系统写入一份新答卷。"""
        path.write_text("".join(json.dumps(item) + "\n" for item in items))

    save([header, *answers])
    report = evaluate(key, path)
    assert report["metrics"]["balanced_accuracy"] == 0.5
    assert report["metrics"]["per_class"]["left"]["recall"] == 1
    assert "answers" not in report and rows[0]["id"] not in json.dumps(report)
    with pytest.raises(ValueError):
        create(path, b"")
    with pytest.raises(ValueError):
        export(out, "side")
    other = tmp_path / "other"
    export(other, "side")
    with pytest.raises(ValueError):
        evaluate(other / "private/key.json", path)
    for h in (
        {"task": "site11"},
        {"clinical_use": ["fit"]},
        {"training": "hybrid"},
        {"kind": "score"},
        {"extra": 1},
        {"input_sha256": "0" * 64},
    ):
        save([{**header, **h}, *answers])
        with pytest.raises(ValueError):
            evaluate(key, path)
    for bad in [
        answers[:-1],
        answers + [answers[0]],
        [*answers[:-1], {"id": "alien", "prediction": None}],
    ]:
        save([header, *bad])
        with pytest.raises(ValueError):
            evaluate(key, path)
    for value in [
        True,
        "left",
        {"left": 1},
        {"left": True, "right": 0},
        {"left": 1.1, "right": -0.1},
        {"left": 0.4, "right": 0.5},
        {"left": float("nan"), "right": 0},
        {"left": 0, "right": float("inf")},
    ]:
        save([header, {**answers[0], "prediction": value}, *answers[1:]])
        with pytest.raises(ValueError):
            evaluate(key, path)
    save([header, *answers])
    path.write_text(path.read_text().replace('"left":', '"left":0.0,"left":', 1))
    with pytest.raises(ValueError):
        evaluate(key, path)
    save([header, {**answers[0], "prediction": None}, *answers[1:]])
    assert evaluate(key, path)["metrics"]["abstained"] == 1
    control = tmp_path / "control.jsonl"
    control.write_bytes(path.read_bytes())
    assert evaluate(key, path, control)["difference"]["estimate"] == 0
    save([{**header, "training": "real", "clinical_use": ["fit"]}, *answers])
    with pytest.raises(ValueError):
        evaluate(key, path, control)
    save(
        [
            {**header, "training": "hybrid", "clinical_use": ["fit", "selection"]},
            *answers,
        ]
    )
    assert evaluate(key, path)["submission"]["training"] == "hybrid"
    control.write_bytes(path.read_bytes())
    save([{**header, "training": "hybrid", "clinical_use": ["fit"]}, *answers])
    with pytest.raises(ValueError, match="真人用途"):
        evaluate(key, path, control)
    save([header, *answers])
    key.write_bytes(key.read_bytes().replace(b'"group":', b'"group":9', 1))
    with pytest.raises(ValueError):
        evaluate(key, path)


def test_three_formulas() -> None:
    """核对 V2、V3 索引与 He 公式的符号、半级移行、回退和无信号处理。"""
    from percuss.metrics.formulas import decision, zone

    x = np.zeros((5, 16, 40))
    for start in (2, 10):
        x[:, start : start + 6, 0] = [1, 1, 3, 3, 3, 3]
        x[:, start : start + 6, 1] = [-2, -2, -2, -2, -2, -2]
    x[1, 4, 0] = 2
    x[2, 5, 0] = 1
    x[3, 4:6, 0] = 2
    x[4, 3] = 0
    z = zone(x[:, 2:8])
    assert z[:2].tolist() == [2.5, 3] and np.isnan(z[2:]).all()
    assert decision("he", x) == ["left", "right", None, None, None]
    assert decision("betensky", x)[-1] is None
    assert decision("yoshida", x)[0] == "left"


@pytest.mark.parametrize("task", ["side", "site11", "site15", "patch48"])
def test_external_cli(
    task: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """隔离工作目录，丢弃输入后只凭答卷与评分依据重算。"""
    import subprocess
    import sys

    from typer.testing import CliRunner

    from percuss.cli import app

    script = Path(__file__).resolve().parents[1] / "examples/bench_predict.py"
    monkeypatch.chdir(tmp_path)
    cli = CliRunner()

    def ok(*args: str) -> str:
        """任何子命令误入原五折路径都会在空目录失败。"""
        r = cli.invoke(app, ["bench", *args])
        assert r.exit_code == 0, (r.output, r.exception)
        return r.output

    ok("export", "--task", task, "--out", "exam")
    source = Path("exam/inputs.jsonl")
    ok("baseline", "--inputs", str(source), "--out", "control.jsonl")
    if task == "side":
        subprocess.run(
            [sys.executable, "-I", "-S", str(script), str(source), "answers.jsonl"],
            check=True,
        )
    else:
        Path("answers.jsonl").write_bytes(Path("control.jsonl").read_bytes())
    source.unlink()
    args = [
        "evaluate",
        "--key",
        "exam/private/key.json",
        "--predictions",
        "answers.jsonl",
        "--against",
        "control.jsonl",
    ]
    result = json.loads(ok(*args))
    assert result["submission"]["task"] == task
    assert result["difference"]["valid"] > 0
    assert result["metrics"]["total"] == (48 if task in {"side", "patch48"} else 19)
    assert not Path("runs").exists()
    ok(*args, "--json", "summary.json")
    assert json.loads(Path("summary.json").read_text()) == result
    assert cli.invoke(app, ["bench", *args, "--json", "answers.jsonl"]).exit_code != 0
    assert cli.invoke(app, ["bench", "--model", "cnn", *args]).exit_code != 0


def test_invalid_data_combinations(tmp_path: Path) -> None:
    """禁止从真人生成分块、混淆数据源或省略留出折。"""
    from percuss.bench.datasets import export

    for name, task in [
        ("otva", "patch48"),
        ("otva", "side"),
        ("simulation", "side"),
        ("demo", "unknown"),
    ]:
        with pytest.raises(ValueError):
            export(tmp_path / "roll", task, name)
    with pytest.raises(ValueError):
        export(tmp_path / "roll", "side", "demo", archive=tmp_path / "input")


def test_decimal_limits() -> None:
    """十进制输入恰好达到八成的最短名单不能多算一名。"""
    from percuss.bench.grading import grade

    v = np.zeros((1, 11))
    v[0, :4] = [0.7, 0.1, 0.1, 0.1]
    a = grade("site11", np.array([2]), v, probability=True)
    assert a["size80"] == 2 and a["coverage80"] == 0
    v[0, :4] = [0.7 - 1e-9, 0.1 + 1e-9 / 3, 0.1 + 1e-9 / 3, 0.1 + 1e-9 / 3]
    assert grade("site11", np.array([2]), v, probability=True)["size80"] == 3
    assert (
        grade("site15", np.array([12]), np.ones((1, 15)) / 15, probability=True)[
            "size80"
        ]
        == 12
    )


def test_projection_for_submission() -> None:
    """单精度分块允许总和存在微小误差，左右聚合后仍须严格落在零到一内。"""
    from percuss.bench.baselines import project

    p = np.zeros((1, 48))
    p[0, :2] = [0.6, 0.40000005]
    assert project("side", p).tolist() == [[1.0, 0.0]]
    assert project("site15", p)[0].sum() == pytest.approx(1)
    assert project("patch48", p)[0].sum() == pytest.approx(1)
    p[0, 0] = 0.65
    with pytest.raises(ValueError):
        project("side", p)


def test_protocol_snapshot() -> None:
    """锁定原协议、真人任务的分母以及方法清单。"""
    from checks.bench_v2 import reference, simulation_reference

    for task, folds in simulation_reference().items():
        assert all(
            row["total"] == (2200 if task in ("site11", "site15") else 4000)
            for row in folds
        )
    scores = reference()
    for task, methods in scores.items():
        assert all(
            row["total"] == (234 if task == "side" else 202) for row in methods.values()
        )


def test_invalid_geometry() -> None:
    """负下标不能落在最后一块，坐标必须为有限的三维数。"""
    from percuss.bench.datasets import verify_geometry

    position = np.zeros((1, 3))
    centers = np.ones((48, 3))
    for patch in (-1, 48, 1.5):
        with pytest.raises(ValueError):
            verify_geometry(np.array([patch]), position, centers)
    centers[3, 1] = np.nan
    with pytest.raises(ValueError):
        verify_geometry(np.array([3]), position, centers)
