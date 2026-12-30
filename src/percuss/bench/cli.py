"""区分历史训练命令和基于文件的出题、对照、独立评分。"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer

from percuss.run import record

bench = typer.Typer(
    invoke_without_command=True,
    no_args_is_help=False,
    help="不指定子命令时运行原五折考场。文件评测使用 export、baseline、evaluate。",
)


@bench.callback()
def legacy(
    ctx: typer.Context,
    data: Path = Path("data"),
    runs: Path = Path("runs"),
    model: str | None = typer.Option(None, help="旧版模型名或 模块:类名"),
    jobs: int = typer.Option(1, min=1, max=4),
) -> None:
    """保留原入口。子命令不会加载训练代码、核对 CNN 或创建运行目录。"""
    if ctx.invoked_subcommand is not None:
        if any(
            (source := ctx.get_parameter_source(k)) is not None
            and source.name == "COMMANDLINE"
            for k in ("model", "data", "runs", "jobs")
        ):
            raise typer.BadParameter(
                "旧版选项不能与子命令混用。导出选项请放到 export 后。"
            )
        return
    with record(runs, "bench", model=model, jobs=jobs) as timings:
        try:
            from percuss.bench.runner import run

            run(data, runs, model, jobs, timings)
        except (ImportError, OSError, TypeError, ValueError) as error:
            typer.echo(f"考试停止。{error}", err=True)
            raise typer.Exit(1) from error


@contextmanager
def errors() -> Iterator[None]:
    """输入错误以非零退出，不向终端打印文件内容。"""
    try:
        yield
    except (
        OSError,
        EOFError,
        KeyError,
        IndexError,
        OverflowError,
        AssertionError,
    ) as error:
        typer.echo("未完成，请核对输入文件、存档和输出权限。", err=True)
        raise typer.Exit(2) from error
    except (ValueError, RuntimeError) as error:
        typer.echo(f"未完成。{error}", err=True)
        raise typer.Exit(2) from error


@bench.command("export")
def export_command(
    out: Annotated[Path, typer.Option(help="尚不存在的试卷目录")],
    task: Annotated[str, typer.Option(help="side、site11、site15 或 patch48")],
    dataset: str = typer.Option("demo", help="demo、simulation 或 otva"),
    fold: int | None = typer.Option(None, min=0, max=4),
    runs: Path = Path("runs"),
    archive: Path | None = None,
    diagnosis: Path | None = None,
) -> None:
    """本地生成 inputs.jsonl 和独立的 private/key.json。"""
    from percuss.bench.datasets import export

    with errors():
        n = export(
            out,
            task,
            dataset,
            runs=runs,
            fold=fold,
            archive=archive,
            diagnosis=diagnosis,
        )
        typer.echo(f"{dataset} / {task} 共 {n} 题。只向本地参测程序提供 inputs.jsonl。")
        if dataset == "otva":
            typer.echo(
                "试卷含真人波形，仅限获准的本地研究。该组已用于检验，只能作探索。"
            )


@bench.command("baseline")
def baseline_command(
    inputs: Annotated[Path, typer.Option()],
    out: Annotated[Path, typer.Option()],
    runs: Path = Path("runs"),
    name: str = typer.Option(
        "uniform",
        help="uniform、yoshida、betensky、he、v2、cnn、cnn-calibrated、fold-cnn",
    ),
) -> None:
    """只读试卷，用指定方法生成标准答卷。"""
    from percuss.bench.baselines import baseline

    with errors():
        n = baseline(inputs, out, name, runs=runs)
        typer.echo(f"{name} 已生成 {n} 条回答。")


@bench.command("evaluate")
def evaluate_command(
    key: Annotated[Path, typer.Option()],
    predictions: Annotated[Path, typer.Option()],
    against: Annotated[
        Path | None, typer.Option(help="同卷另一份答卷，计算当前减对照")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="新建汇总文件，默认向终端输出 JSON")
    ] = None,
) -> None:
    """只需评分依据和答卷，从文件核对任务和数据集。"""
    from percuss.bench.exchange import create, encode, evaluate

    with errors():
        report = evaluate(key, predictions, against)
        if json_out is None:
            typer.echo(encode(report).decode().rstrip())
        else:
            create(json_out, encode(report))
            metrics = report["metrics"]
            typer.echo(
                f"第一名答对 {metrics['correct']}/{metrics['total']}，弃答 {metrics['abstained']}。完整分数见汇总文件。"
            )
