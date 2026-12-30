"""用 uv run pytest tests/test_checks_cli.py 核对研究命令的帮助和参数边界，结果显示在终端。"""

from pathlib import Path

import pytest

from checks.__main__ import COMMANDS, main, parser, source


def test_help(capsys: pytest.CaptureFixture) -> None:
    """总帮助包含每一项说明，单条命令的帮助不应运行研究。"""
    root = parser()
    text = root.format_help()
    for command in COMMANDS:
        assert command.name in text and command.help in text
        with pytest.raises(SystemExit) as error:
            root.parse_args([command.name, "--help"])
        assert error.value.code == 0
        assert command.help in capsys.readouterr().out


@pytest.mark.parametrize(
    "line",
    [
        "physics --archive raw",
        "audit --jobs 6",
        "alarm --diagnosis table",
        "inference --jobs 1",
        "results --jobs 1",
        "value --jobs 7",
        "origin --jobs 8",
        "origin --arch raw",
        "origin-final --jobs 2",
        "value-rehearsal --data raw",
        "gap --data raw --archive x --diagnosis y",
        "pairs --archive raw",
        "pairs --package x",
        "quiz --simulate --archive x --diagnosis y",
        "bench-v2 --simulation runs --archive x --diagnosis y",
        "catalog --runs tmp",
        "distribution dist python --jobs 2",
    ],
)
def test_reject_unused(line: str) -> None:
    """不接受未使用的参数、冲突的数据来源、含糊缩写和超过上限的进程数。"""
    with pytest.raises(SystemExit) as error:
        main(line.split())
    assert error.value.code == 2


def test_research_arguments() -> None:
    """核对耗时命令可用的目录、原件和进程数，不建库或训练。"""
    root = parser()
    for name in ["physics", "audit", "alarm"]:
        args = root.parse_args([name, "--data", "raw", "--runs", "out", "--jobs", "5"])
        assert (args.data, args.runs, args.jobs) == (Path("raw"), Path("out"), 5)
    for name, jobs in [("value", 5), ("origin", 7), ("origin-shuffle", 7)]:
        args = root.parse_args(
            [name, "--data", "raw", "--archive", "record.zip", "--jobs", str(jobs)]
        )
        assert args.jobs == jobs
        assert source(args) == (Path("record.zip"), Path("raw/otva/Diagnosis.xlsx"))
    assert source(root.parse_args(["results"])) == (
        Path("data/otva/PVCVTRawECGData.zip"),
        Path("data/otva/Diagnosis.xlsx"),
    )
