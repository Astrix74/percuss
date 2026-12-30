"""用模拟波形和临时制作的压缩包检查出题、答卷和汇总，不连接网络。"""

import hashlib
import json
import re
import socket
import sys
from pathlib import Path
from typing import TextIO
from zipfile import ZipFile

import numpy as np
import pytest
from typer.testing import CliRunner

from checks import quiz
from percuss.cli import app
from percuss.infer.bundle import MODEL
from percuss.quiz import make, score
from percuss.sources import SOURCES
from percuss.study import records


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """出题、评分和核对命令都不得连接网络。"""

    def forbidden(*args, **kwargs):
        """任何连接尝试都让测试失败。"""
        pytest.fail("小考场不能联网。")

    monkeypatch.setattr(socket.socket, "connect", forbidden)


def command(*args: str | Path, ok: bool = True) -> str:
    """从正式命令入口运行，区分正常结果和拒绝评分。"""
    result = CliRunner().invoke(app, ["quiz", *map(str, args)])
    assert result.exit_code == (0 if ok else 2), result.output
    return result.output


@pytest.fixture
def simulated(tmp_path: Path) -> Path:
    """只使用随包的模拟题。"""
    command("make", "--out", tmp_path)
    return tmp_path


def read(path: Path) -> list[dict]:
    """将逐行题目读回，检查外部使用者能得到的信息。"""
    return [
        json.loads(line) for line in (path / "questions.jsonl").read_text().splitlines()
    ]


def restore(text: str) -> np.ndarray:
    """从提示词按导联和拍别还原数字，逐项检查精度。"""
    rows = re.findall(r"^(I|II|V[1-6]) (.+)$", text, re.MULTILINE)
    assert [lead for lead, _ in rows] == [
        "I",
        "II",
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
    ] * 2
    assert all(re.fullmatch(r"-?\d+\.\d{2}( -?\d+\.\d{2}){39}", row) for _, row in rows)
    return np.array([row.split() for _, row in rows], dtype=np.float32)


def test_quiz_waveform() -> None:
    """每个采样位置都保留，前八行是早搏，后八行是正常心跳。"""
    waves = np.arange(-320, 320, dtype=np.float32).reshape(16, 40) / 123
    np.testing.assert_allclose(restore(make.prompt(waves, False)), waves, atol=0.00501)


@pytest.mark.realdata
def test_quiz_roundtrip() -> None:
    """只汇报试验组总人数和两位小数造成的最大偏差。"""
    try:
        make.verify()
        cohort = records.cohort(Path("data"))
        complete = cohort["has_pvc"] & cohort["has_sinus"]
        count = int(complete.sum())
        worst = 0.0
        for waves in cohort["x"][complete]:
            after = restore(make.prompt(waves, False))
            change = abs(make.network(waves)["left"] - make.network(after)["left"])
            if not np.isfinite(change):
                raise ValueError("概率无效。")
            worst = max(worst, change)
    except (AssertionError, LookupError, OSError, ValueError, RuntimeError):
        pytest.fail("试验组资料或波形读回检查失败。", pytrace=False)
    print(f"共 {count} 人，左侧概率最大变化为 {worst:.6f}。")
    assert count == 80 and worst <= 0.01


def test_quiz_prompt(simulated: Path) -> None:
    """按校准权重独立还原十一类人数，并检查每道题的说明。"""
    with np.load(MODEL / "calibration.npz") as data:
        w = data["weights"]
        counts = np.rint(w / w.min() - 1).astype(int)[
            [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]
        ]
    assert counts.tolist() == [8, 2, 2, 4, 1, 6, 18, 6, 7, 7, 7]
    names = [
        "LCC",
        "RCC",
        "LCC-RCC",
        "AMC",
        "Summit",
        "AC",
        "LC",
        "RC",
        "AnteriorSeptal",
        "PosteriorSeptal",
        "FreeWall",
    ]
    for question in read(simulated):
        body = question["prompt"]
        restore(body)
        for part in [
            "模拟",
            "流出道",
            "早搏",
            "正常心跳",
            "5 ms",
            "均方根",
            "I、II、V1",
            "80 人",
            "左侧 17 人",
            "右侧 63 人",
            "68 人",
            "仅供参考",
            "left",
            "sites",
            "no_answer",
            "左冠窦",
            "左右冠窦交界",
            "主动脉瓣与二尖瓣",
            "左室顶部",
            "肺动脉瓣前窦",
            "肺动脉瓣左窦",
            "肺动脉瓣右窦",
            "前间隔",
            "后间隔",
            "游离壁",
        ]:
            assert part in body
        assert all(
            f"{name} {count} 人" in body
            for name, count in zip(names, counts, strict=True)
        )


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """用虚构编号、表格和分拍结果保留正式人数及筛选条件。"""
    archive, table = tmp_path / "waves.zip", tmp_path / "labels.xlsx"
    rows = [
        '<row><c r="A1"><v>HospitalID</v></c><c r="B1"><v>LeftRight</v></c><c r="C1"><v>Sublocation</v></c></row>'
    ]
    with ZipFile(archive, "w") as z:
        z.writestr("private/99887766.csv", "excluded")
        for i in range(250):
            ident = 88990000 + i
            z.writestr(f"private/{ident}.csv", str(i))
            side = "Left" if i % 2 else "Right"
            site = ("LCC" if i % 2 else "LC") if i < 202 else ""
            rows.append(
                f'<row><c r="A{i + 2}"><v>{ident}</v></c><c r="B{i + 2}"><v>{side}</v></c><c r="C{i + 2}"><v>{site}</v></c></row>'
            )
    with ZipFile(table, "w") as z:
        z.writestr(
            "xl/worksheets/sheet1.xml",
            "<worksheet><sheetData>" + "".join(rows) + "</sheetData></worksheet>",
        )
    for path, name in ((archive, records.WAVES), (table, records.DIAGNOSIS)):
        monkeypatch.setitem(
            SOURCES["otva"][name], "md5", hashlib.md5(path.read_bytes()).hexdigest()
        )

    def beats(stream: TextIO) -> tuple[np.ndarray, bool, bool]:
        """末十六人分别缺少一种心跳，首点标记虚构顺序。"""
        index = int(stream.read())
        waves = np.ones((16, 40), dtype=np.float32)
        waves[0, 0] = index
        return waves, index < 242, index < 234 or index >= 242

    monkeypatch.setattr(records, "beats", beats)
    monkeypatch.setattr(records, "pilot_ids", lambda: ("99887766",))
    baseline = make.network(np.ones((16, 40), dtype=np.float32))
    monkeypatch.setattr(make, "network", lambda waves: baseline)
    return archive, table


@pytest.fixture
def human(tmp_path: Path, fake: tuple[Path, Path]) -> Path:
    """从假原始文件走完整出题入口。"""
    out = tmp_path / "quiz"
    command("make", "--archive", fake[0], "--diagnosis", fake[1], "--out", out)
    return out


def test_quiz_identity(human: Path) -> None:
    """题面没有来源、诊断或预测，题号不携带原始顺序。"""
    questions = read(human)
    key = json.loads((human / "key.json").read_text())
    assert all(set(q) == {"prompt", "id"} for q in questions)
    assert [q["id"] for q in questions] == list(key["items"])
    for i, q in enumerate(questions, 1):
        assert re.fullmatch(rf"{i:03}-[0-9a-f]{{8}}", q["id"])
        assert "真人" in q["prompt"]
        assert q["prompt"] == make.prompt(restore(q["prompt"]), False)
    text = (human / "questions.jsonl").read_text() + (human / "key.json").read_text()
    assert not any(
        secret in text
        for secret in [
            "889900",
            "99887766",
            ".csv",
            "private",
            "waves.zip",
            "labels.xlsx",
        ]
    )
    assert [restore(q["prompt"])[0, 0] for q in questions] != list(range(234))


def test_quiz_inputs(
    human: Path, fake: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """压缩包和表格必须先校验，删除试验组后只取完整心跳。"""
    items = json.loads((human / "key.json").read_text())["items"]
    markers = [int(restore(q["prompt"])[0, 0]) for q in read(human)]
    assert sorted(markers) == list(range(234))
    assert sum(item["site"] is not None for item in items.values()) == 202
    assert [item["left"] for item in items.values()] == [bool(i % 2) for i in markers]
    assert sorted(p.name for p in human.parent.iterdir()) == [
        "labels.xlsx",
        "quiz",
        "waves.zip",
    ]
    monkeypatch.setattr(
        records, "extract", lambda *args: pytest.fail("应先检查两个文件。")
    )
    for path in fake:
        original = path.read_bytes()
        path.write_bytes(b"bad")
        assert "校验" in command(
            "make",
            "--archive",
            fake[0],
            "--diagnosis",
            fake[1],
            "--out",
            human.parent / "bad",
            ok=False,
        )
        path.write_bytes(original)


def run_score(folder: Path, replies: list[str]) -> tuple[str, dict]:
    """逐行保留模型原话，读取终端与机器可读的同一次汇总。"""
    ids = [q["id"] for q in read(folder)]
    path = folder / "reply.jsonl"
    path.write_text(
        "".join(json.dumps({"id": k, "reply": v}) + "\n" for k, v in zip(ids, replies))
    )
    result = folder / "result.json"
    output = command("score", path, "--key", folder / "key.json", "--json", result)
    return output, json.loads(result.read_text())


def test_quiz_integrity(simulated: Path) -> None:
    """损坏行只报行号，换题后即使答案编号合法也拒绝。"""
    path = simulated / "reply.jsonl"
    args = ("score", path, "--key", simulated / "key.json")
    line = json.dumps(
        {"id": read(simulated)[0]["id"], "reply": "保密"}, ensure_ascii=False
    )
    for bad in [
        line,
        "保密",
        json.dumps({"id": "未知", "reply": "保密"}),
        '{"id":0,"reply":1}',
    ]:
        path.write_text(line + "\n" + bad)
        error = command(*args, ok=False)
        assert "第 2 行" in error and "保密" not in error
    path.write_text(line)
    with (simulated / "questions.jsonl").open("a") as f:
        f.write(" ")
    assert "校验" in command(*args, ok=False)


def test_quiz_replies(simulated: Path) -> None:
    """允许代码块和文字，左右与部位独立判定，多个答案不能任选。"""
    replies = [
        '说明\n~~~json\n{"left":0.5,"sites":{"AC":0.95}}\n~~~',
        '{"no_answer":true}',
        '{"left":true,"sites":{"LC":1.05}}',
        '{"left":1,"sites":{"LV":1}}',
        '{"left":1} {"left":0}',
        "无",
        "{}",
    ]
    _, result = run_score(simulated, replies)
    assert result["unanswered"] == {
        "missing": 4,
        "declined": 1,
        "invalid_left": 4,
        "invalid_sites": 4,
    }
    for s in [
        '{"LCC":-0.01,"AC":1.01}',
        '{"AC":1.051}',
        '{"LC":0.949}',
        '{"LC":true}',
        '{"LC":NaN}',
    ]:
        assert score.parse('{"left":-0.1,"sites":' + s + "}").sites is None
    assert score.parse('{"left":1.1}').left is None
    assert score.parse('{"left":0}').left == 0
    assert score.parse('{"sites":{"LCC":0.5,"LC":0.5}}').sites is not None


def test_quiz_fallback(human: Path) -> None:
    """空卷仍按全体计分，回退到未经加一的试验比例。"""
    _, result = run_score(human, [])
    left = result["left"]["model"]
    sites = result["sites"]["model"]
    assert left["correct"] == 117 and sites["first"] == 101
    assert left["loss"]["estimate"] == pytest.approx(-np.log([17 / 80, 63 / 80]).mean())
    assert sites["loss"]["estimate"] == pytest.approx(-np.log([8 / 68, 18 / 68]).mean())


def test_quiz_controls(human: Path) -> None:
    """配对比较保留每人一次，确认并列、八成边界和两种区间结论。"""
    items = json.loads((human / "key.json").read_text())["items"]
    output, result = run_score(
        human,
        [
            json.dumps(
                {"left": 0.8 if item["left"] else 0.2, "sites": {"LCC": 0.8, "LC": 0.2}}
            )
            for item in items.values()
        ],
    )
    assert all(
        label in output
        for label in [
            "被测模型",
            "随包模型",
            "只看 V2",
            "全部猜右",
            "左右加人数",
            "95%",
            "AUC 较高",
        ]
    )
    assert result["left"]["right"]["auc"]["estimate"] == 0.5
    assert result["left"]["model"]["confident"] == 234
    assert result["left"]["model"]["wrong"] == 0
    assert result["sites"]["model"]["size"]["estimate"] == 1
    assert result["sites"]["model"]["covered"] == 101
    assert result["sites"]["counts"]["first"] == 101
    assert result["difference"]["auc"]["valid"] == 2000
    assert result["difference"]["auc"]["ci95"] == pytest.approx([0.5, 0.5])
    text, _ = run_score(
        human, [json.dumps({"left": item["v2"]}) for item in items.values()]
    )
    assert "没有看出差别" in text


def test_quiz_people(human: Path) -> None:
    """有人缺少细分部位时，左右加人数仍要使用同一个人的左侧概率。"""
    key = human / "key.json"
    meta = json.loads(key.read_text())
    for item in meta["items"].values():
        item["network"]["left"] = float(item["left"])
    key.write_text(json.dumps(meta))
    _, result = run_score(human, [json.dumps({"no_answer": True})] * 234)
    assert result["sites"]["counts"]["first"] == 202


def test_quiz_reference(
    fake: tuple[Path, Path],
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """假资料与公布成绩不符，核对命令必须报告失败。"""
    monkeypatch.setattr(
        sys, "argv", ["quiz", "--archive", str(fake[0]), "--diagnosis", str(fake[1])]
    )
    assert quiz.main() == 1
    text = capsys.readouterr().out
    assert "回填答案答对为 117/234" in text and "随包模型答对为 117/234" in text
    assert "不一致" in text and "117/234" in text
    assert "889900" not in text and "prompt" not in text


def test_quiz_simulated(simulated: Path) -> None:
    """模拟题每处一道，答对数只检查格式，不显示推断区间。"""
    items = json.loads((simulated / "key.json").read_text())["items"]
    assert len({item["site"] for item in items.values()}) == len(items) == 11
    output, result = run_score(
        simulated,
        [
            json.dumps({"left": int(item["left"]), "sites": {item["site"]: 1}})
            for item in items.values()
        ],
    )
    assert "只检查格式" in output and "11/11" in output
    assert "区间" not in output and "ci95" not in str(result)
    assert result["left"]["model"] == {"correct": 11}
    assert result["sites"]["model"] == {"first": 11, "covered": 11}


@pytest.mark.realdata
def test_quiz_examples() -> None:
    """从留出波形和该折权重复算，拒绝替换样本或错用其他模型。"""
    saved = json.loads(make.SIMULATED.read_text())
    for (x, a), (waves, b) in zip(quiz.examples(), saved, strict=True):
        np.testing.assert_array_equal(x, waves)
        for key in ("left", "site", "v2", "ratio"):
            assert a[key] == b[key]
        assert a["network"]["left"] == pytest.approx(b["network"]["left"], abs=1e-6)
        assert a["network"]["sites"] == pytest.approx(b["network"]["sites"], abs=1e-6)


def test_quiz_summary(human: Path) -> None:
    """终端和汇总里都没有逐题记录、题面或模型原话。"""
    output, result = run_score(human, ["不应出现的原话"])
    text = output + json.dumps(result, ensure_ascii=False)
    assert not any(q["id"] in text for q in read(human))
    assert not any(
        s in text for s in ["不应出现的原话", "prompt", "reply", "items", "889900"]
    )


def test_quiz_output_alias(simulated: Path) -> None:
    """成绩文件即使换了文件名也不能覆盖评分依据。"""
    run_score(simulated, ['{"no_answer":true}'] * 11)
    target = simulated / "other.json"
    key = simulated / "key.json"
    original = key.read_bytes()
    target.hardlink_to(key)
    command(
        "score", simulated / "reply.jsonl", "--key", key, "--json", target, ok=False
    )
    assert key.read_bytes() == original
