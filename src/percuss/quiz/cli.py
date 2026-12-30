"""提供离线出题和评分命令，调用大语言模型由使用者负责。"""

from pathlib import Path
from typing import Annotated

import typer

from . import QuizError

quiz = typer.Typer(no_args_is_help=True, help="为大语言模型出题或评分，过程不联网。")


@quiz.command("make")
def make_command(
    out: Annotated[Path, typer.Option(help="保存题目和评分依据。")] = Path("runs/quiz"),
    archive: Annotated[Path | None, typer.Option(help="提供原始心电图压缩包。")] = None,
    diagnosis: Annotated[Path | None, typer.Option(help="提供原始诊断表。")] = None,
) -> None:
    """生成模拟题，同时指定压缩包和诊断表时生成真人题。"""
    from .make import generate

    try:
        n = generate(out, archive, diagnosis)
    except QuizError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from None
    except (OSError, ValueError, RuntimeError):
        typer.echo("无法生成题目，请检查资料、模型和输出目录。", err=True)
        raise typer.Exit(2) from None
    kind = "真人" if archive else "模拟"
    typer.echo(f"已写入 {n} 道{kind}题。请仅向模型提供每题的 prompt，保管好 key.json。")


@quiz.command("score")
def score_command(
    replies: Annotated[Path, typer.Argument(help="提供逐行保存的答案文件。")],
    key: Annotated[Path, typer.Option(help="指向与题目一起生成的 key.json。")],
    output: Annotated[
        Path | None, typer.Option("--json", help="另存成绩汇总。")
    ] = None,
) -> None:
    """按题号核对答案，打印与对照并列的汇总。"""
    import json

    from .score import display, evaluate

    try:
        result = evaluate(replies, key)
        if output:
            if any(
                output.resolve() == path.resolve()
                or (output.exists() and path.exists() and output.samefile(path))
                for path in (replies, key, key.with_name("questions.jsonl"))
            ):
                raise QuizError("汇总文件不能覆盖题目、评分依据或答案文件。")
            output.write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        typer.echo(display(result))
    except QuizError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from None
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        RecursionError,
    ):
        typer.echo("无法评分，请检查答案文件、题目目录和汇总路径。", err=True)
        raise typer.Exit(2) from None
