"""在临时目录用合成资料运行终考命令，让持锁的子进程在指定位置被强制结束。"""

import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from percuss.cli import app
from percuss.infer.calibrate import Calibration
from percuss.study import exam
from percuss.study import files as artifacts
from percuss.study.records import DIAGNOSIS, WAVES


def synthetic(mp: pytest.MonkeyPatch) -> None:
    """替换仓库、拟合和数值计算，文件锁、来源校验、留档、恢复、评分标记走正式入口。"""

    def checkout(freezing: bool) -> str:
        """用临时文件模拟干净仓库和提交编号。"""
        if any(p.name != "frozen.json" for p in Path("study").iterdir()):
            raise ValueError("工作区不干净")
        return Path("commit").read_text()

    def extract(*_: object) -> dict[str, np.ndarray]:
        """构造可区分首次提取与重取的假心跳。"""
        count = 1 + int(Path("../locked/study/extracted.json").exists())
        return {
            "ids": np.array(["1"]),
            "x": np.full((1, 16, 40), count),
            "has_pvc": np.ones(1, bool),
            "has_sinus": np.ones(1, bool),
        }

    mp.setattr(exam, "checkout", checkout)
    mp.setattr(exam, "model_files", lambda runs: {"seeds": [runs / "model"]})
    mp.setattr(exam, "fitting_digest", lambda *_: "fixed")
    mp.setattr(exam, "freeze_fit", lambda *_: None)
    mp.setattr(exam, "calibration_file", lambda *_: Calibration(0, 1, 1, np.ones(13)))
    mp.setattr(exam, "extract", extract)
    mp.setattr(exam, "diagnoses", lambda *_: {"left": np.array([True])})
    mp.setattr(exam, "predictions", lambda *_: {"seed": np.array([1.0])})
    mp.setattr(exam, "score", lambda *_: ({"n": 1}, {"p": np.array([1.0])}))


def interrupt(mp: pytest.MonkeyPatch, point: str) -> None:
    """只在子进程打断写入。SIGKILL 不会执行清理代码。"""

    def kill(*_: object) -> None:
        """直接终止测试子进程，模拟无法清理现场的中断。"""
        os.kill(os.getpid(), signal.SIGKILL)

    seal, rename, replace = artifacts.seal, Path.rename, Path.replace

    def writing(path: Path, content: dict, *, arrays: bool = False) -> str:
        """在写凭据或评分标记时中断，区分部分写入和完整写入。"""
        if point == "mkdir" and path.parent.name == "extract-001":
            kill()
        if (point == path.name and path.parent.name == "extract-001") or (
            point == "partial-mark" and path.name == "scoring.json"
        ):
            with path.open("xb") as stream:
                stream.write(b"{")
                stream.flush()
                kill()
        result = seal(path, content, arrays=arrays)
        if path.name == point == "scoring.json":
            kill()
        return result

    def moving(source: Path, target: Path) -> Path:
        """在移动新旧心跳或凭据后中断，检查下一次如何恢复。"""
        result = rename(source, target)
        if (
            target.name == "beats.npz"
            and point == "new"
            and target.parent.name == "study"
        ):
            kill()
        if target.parent.name == "extract-001" and point == "old-" + target.name:
            kill()
        return result

    def replacing(source: Path, target: Path) -> Path:
        """在冻结记录替换后中断，检查重试是否重复归档。"""
        if point == "refreeze" and target == Path("study/frozen.json"):
            kill()
        return replace(source, target)

    mp.setattr(artifacts, "seal", writing)
    mp.setattr(Path, "rename", moving)
    mp.setattr(Path, "replace", replacing)
    if point in ("extract", "diagnoses"):
        mp.setattr(exam, point, kill)


def command(step: str, note: str = "", *, stop: str = "", error: str = "") -> None:
    """中断时启动真实子进程，恢复时直接调用原来的命令，核对进程状态和提示。"""
    args = ["study", "--rehearsal", "--runs", str(Path.cwd().parents[1]), "--" + step]
    if note:
        args.extend(["--retry-note", note])
    if stop:
        process = subprocess.run(
            [sys.executable, __file__, stop, *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=45,
        )
        assert process.returncode == -signal.SIGKILL, process.stdout + process.stderr
    else:
        result = CliRunner().invoke(app, args)
        assert result.exit_code == int(bool(error)), (result.output, result.exception)
        assert error in result.output


@pytest.fixture
def history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """在临时目录准备已冻结的假考试，供各中断点独立重试。"""
    demo = tmp_path / "rehearsal"
    clone = demo / "clone"
    for folder in (clone / "study", demo / "locked", demo / "fit"):
        folder.mkdir(parents=True)
    monkeypatch.chdir(clone)
    synthetic(monkeypatch)
    Path("commit").write_text("a" * 40)
    for f in (
        Path("uv.lock"),
        Path("pyproject.toml"),
        tmp_path / "model",
        demo / "fit/calibration.npz",
    ):
        f.write_bytes(b"demo")
    artifacts.seal(demo / "fit/train.npz", {"ids": np.array(["2"])}, arrays=True)
    checks = {}
    for name in (WAVES, DIAGNOSIS):
        path = demo / "locked" / name
        artifacts.seal(path, {"demo": name})
        checks[name] = hashlib.md5(path.read_bytes()).hexdigest()
    artifacts.seal(demo / "sources.json", checks)
    command("freeze")
    return demo / "locked/study"


@pytest.mark.parametrize(
    "point",
    ["mkdir", "frozen.json", "started.json", "beats.npz", "extract", "diagnoses"],
)
def test_incomplete(history: Path, point: str) -> None:
    """没有提取完成凭据或评分标记时，保留所有残件并补记中断。"""
    step = "score" if point == "diagnoses" else "extract"
    if step == "score":
        command("extract")
    command(step, stop=point)
    target = history / f"{step}-001"
    files = {p: p.read_bytes() for p in target.iterdir() if p.is_file()}
    assert not (target / "failed.json").exists()
    command(step, error="--retry-note")
    failure = json.loads((target / "failed.json").read_text())
    assert failure["reason"] == "中断" and failure["time"]
    assert all(p.read_bytes() == v for p, v in files.items())
    command(step, "核实中断，继续")
    assert (history / f"{step}-002/started.json").is_file()
    assert (
        history / ("completed.json" if step == "score" else "extracted.json")
    ).is_file()


@pytest.mark.parametrize(
    ("step", "point"),
    [
        ("extract", "new"),
        ("reextract", "old-beats.npz"),
        ("reextract", "old-extracted.json"),
        ("reextract", "new"),
    ],
)
def test_publish_beats(history: Path, step: str, point: str) -> None:
    """只补齐已经封存的心跳。即使没有压缩包也能收尾，并且原件可复核。"""
    if step == "reextract":
        command("extract")
    command(step, "修正分拍", stop=point)
    (history.parent / WAVES).rename(history.parent / "hidden.zip")
    command(step, "核实中断，继续")
    assert not (history / f"{step}-002").exists()
    record = json.loads((history / "extracted.json").read_text())
    artifacts.read_only(history / "beats.npz", record["sha256"])
    if step == "reextract":
        old = history / "extract-001"
        artifacts.read_only(old / "beats.npz", record["previous_sha256"])
        artifacts.read_only(
            old / "extracted.json", artifacts.sha(old / "succeeded.json")
        )
        assert record["changed_people"] == 1
        assert artifacts.load(history / "beats.npz")["x"].min() == 2
    command("score")
    assert (history / "completed.json").exists()


def test_interrupted_again(history: Path) -> None:
    """补齐途中再中断一次，下一条评分命令仍能接着收尾。"""
    command("extract")
    command("reextract", "修正分拍", stop="old-beats.npz")
    command("reextract", "继续归档", stop="old-extracted.json")
    (history.parent / WAVES).rename(history.parent / "hidden.zip")
    command("score")
    assert (history / "completed.json").exists()
    assert (history / "reextract-001/resumed.json").exists()
    assert artifacts.load(history / "extract-001/beats.npz")["x"].min() == 1
    assert artifacts.load(history / "beats.npz")["x"].min() == 2


def test_refreeze_interrupted(history: Path) -> None:
    """归档已完成而工作副本还在旧版本，不应多出另一版冻结记录。"""
    command("extract")
    Path("commit").write_text("b" * 40)
    command("refreeze", "修正解析", stop="refreeze")
    frozen = Path("study/frozen.json")
    assert artifacts.sha(frozen) == artifacts.sha(history / "frozen-001.json")
    new = artifacts.sha(history / "frozen-002.json")
    command("refreeze", "核实中断，继续")
    artifacts.read_only(frozen, new)
    assert not (history / "frozen-003.json").exists()
    command("score")
    assert (history / "completed.json").exists()


@pytest.mark.parametrize("point", ["scoring.json", "partial-mark"])
def test_no_recovery_after_mark(history: Path, point: str) -> None:
    """写了评分标记后被杀，即使没来得及写出任何结果，也禁止重开。"""
    command("extract")
    command("score", stop=point)
    assert (history / "scoring.json").exists()
    assert not (history / "completed.json").exists()
    for step in ("extract", "reextract", "score", "refreeze"):
        command(step, "不能重来", error="禁止")
    assert not (history / "score-001/failed.json").exists()


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as patches:
        synthetic(patches)
        interrupt(patches, sys.argv.pop(1))
        app()
