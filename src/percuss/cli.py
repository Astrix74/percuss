"""提供数据获取和可复现研究所需的命令行入口。"""

from pathlib import Path
from time import perf_counter

import typer

from percuss.data.fetch import SOURCES, fetch_group
from percuss.run import record

app = typer.Typer(no_args_is_help=True, help="从心肌激动模拟心电图，用于研究和教学。")


@app.command()
def bench(
    data: Path = Path("data"),
    runs: Path = Path("runs"),
    model: str | None = typer.Option(None, help="内置名称或 模块:类名，默认考六种模型"),
    jobs: int = typer.Option(1, min=1, max=4),
    exam: bool = typer.Option(False, help="仅在主评分完成后，给六种模型一次终考评分"),
) -> None:
    """在第三阶段第一批的十八个世界和试验组上比较定位模型。"""
    if exam and model is not None:
        raise typer.BadParameter("--exam 只考固定的六种模型，不能指定 --model")
    with record(
        runs, "bench-exam" if exam else "bench", model=model, jobs=jobs
    ) as timings:
        try:
            if exam:
                from percuss.bench.final import run_exam

                run_exam(runs)
                return
            from percuss.bench.runner import run

            run(data, runs, model, jobs, timings)
        except (ImportError, OSError, TypeError, ValueError) as error:
            typer.echo(f"考试停止。{error}", err=True)
            raise typer.Exit(1) from error


@app.command()
def study(
    data: Path = Path("data"),
    runs: Path = Path("runs"),
    freeze: bool = False,
    refreeze: bool = False,
    extract: bool = False,
    reextract: bool = False,
    score: bool = False,
    rehearsal: bool = False,
    retry_note: str = "",
) -> None:
    """依次冻结、取心跳、评分。--rehearsal 仅用于独立演练副本。"""
    flags = {
        "freeze": freeze,
        "refreeze": refreeze,
        "extract": extract,
        "reextract": reextract,
        "score": score,
    }
    if sum(flags.values()) != 1:
        raise typer.BadParameter(
            "必须且只能选择 --freeze、--refreeze、--extract、--reextract、--score 之一"
        )
    from percuss.study.exam import run

    step = next(k for k, v in flags.items() if v)
    try:
        run(step, data.resolve(), runs.resolve(), rehearsal, retry_note)
    except OSError:
        typer.echo("终考停止。文件读写错误 1 处", err=True)
        raise typer.Exit(1) from None
    except (ValueError, ArithmeticError) as error:
        typer.echo(f"终考停止。{error}", err=True)
        raise typer.Exit(1) from error


@app.command()
def fetch(
    groups: list[str], data: Path = Path("data"), runs: Path = Path("runs")
) -> None:
    """按类别下载并校验 hearts、torsos 或 otva，真人记录只提取固定试验组。"""
    if not set(groups) <= set(SOURCES):
        raise typer.BadParameter("可选类别为 hearts、torsos、otva")
    with record(runs, "fetch", groups=groups) as timings:
        for group in groups:
            start = perf_counter()
            fetch_group(data, group)
            if group == "otva":
                from percuss.data.otva import install_pilot

                install_pilot(data)
            timings[group] = perf_counter() - start


@app.command()
def build(
    data: Path = Path("data"),
    runs: Path = Path("runs"),
    patients: int = typer.Option(3000, min=1),
    jobs: int = typer.Option(5, min=1, max=5),
    single: bool = False,
) -> None:
    """按病例编号续建案例库，--single 用平均心脏和平均躯干做小规模验证。"""
    from percuss.infer.library import SEED
    from percuss.infer.library import build as generate_library
    from percuss.physics import simulation

    with record(
        runs,
        "build",
        seed=SEED,
        patients=patients,
        jobs=jobs,
        single=single,
        physics_version=simulation.PHYSICS_VERSION,
    ) as timings:
        start = perf_counter()
        generate_library(data, runs, patients, jobs, single)
        timings["library"] = perf_counter() - start


@app.command()
def train(
    data: Path = Path("data"),
    runs: Path = Path("runs"),
    jobs: int = typer.Option(5, min=1, max=5),
    single: bool = False,
) -> None:
    """在 CPU 上选档并做五折考试，双心跳主模型另配五个只看早搏的对照。"""
    from percuss.infer.training import run_training
    from percuss.physics import simulation

    with record(
        runs,
        "train",
        jobs=jobs,
        single=single,
        epochs=10,
        max_lr=0.004,
        physics_version=simulation.PHYSICS_VERSION,
    ) as timings:
        run_training(data, runs, jobs, timings, single)
