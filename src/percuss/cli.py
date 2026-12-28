"""提供单人报告、数据获取和可复现研究所需的命令行入口。"""

import json
from pathlib import Path
from time import perf_counter
from typing import Annotated

import typer

from percuss.quiz import quiz
from percuss.run import record
from percuss.sources import SOURCES, fetch_group

app = typer.Typer(no_args_is_help=True, help="从心肌激动模拟心电图，用于研究和教学。")
app.add_typer(quiz, name="quiz")


@app.command()
def explore(
    out: Annotated[Path, typer.Option(help="指定互动页面的保存路径。")] = Path(
        "explore.html"
    ),
) -> None:
    """保存离线互动页面，点选模拟起点并查看心电图与模型判断。"""
    if out.is_dir():
        typer.echo("保存路径是目录，请用 --out 指定文件。", err=True)
        raise typer.Exit(2)
    try:
        out.write_bytes((Path(__file__).parent / "viewer/explore.html").read_bytes())
    except OSError:
        typer.echo("无法写入互动页面，请检查输出目录和权限。", err=True)
        raise typer.Exit(1) from None
    typer.echo("已写入离线互动页面。仅供研究和教学，不能用于诊断。")


@app.command()
def locate(
    record: Annotated[Path, typer.Argument(help="提供十二导联 CSV 文件。")],
    fs: Annotated[
        str | None,
        typer.Option(
            metavar="Hz", help="指定每秒采样次数。有等间隔的 time 列时可以省略。"
        ),
    ] = None,
    beat: Annotated[
        str | None, typer.Option(metavar="编号", help="改选早搏组，编号从 1 开始。")
    ] = None,
    out: Annotated[
        Path, typer.Option(help="指定 HTML 报告路径，同时写出同名 JSON。")
    ] = Path("report.html"),
) -> None:
    """从十二导联记录中选择早搏并生成单人报告，仅供研究和教学。"""
    from percuss.viewer import CALIBRATION_WARNING, NoEctopic, html, report
    from percuss.viewer.record import read

    def integer(value: str | None, option: str) -> int | None:
        """用中文指出不是整数的选项，避免回显用户输入。"""
        try:
            return int(value) if value is not None else None
        except ValueError:
            raise ValueError(f"{option} 须填写整数。") from None

    try:
        page = (
            out if out.suffix.lower() in {".html", ".htm"} else out.with_suffix(".html")
        )
        target = page.with_suffix(".json")
        for path in (page, target):
            if path.is_dir():
                raise ValueError("报告路径是目录，请用 --out 指定文件。")
            if path.exists() and record.exists() and path.samefile(record):
                raise ValueError("报告路径与输入文件相同，请更换 --out。")
        recording = read(record, integer(fs, "--fs"))
        if recording.duration_warning:
            typer.echo(recording.duration_warning, err=True)
        data = report(recording, integer(beat, "--beat"))
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False)
        page.write_text(html(payload), encoding="utf-8")
        target.write_text(payload + "\n", encoding="utf-8")
    except NoEctopic as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(3) from None
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from None
    except RuntimeError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from None
    except OSError:
        typer.echo("无法写入报告，请检查输出目录和权限。", err=True)
        raise typer.Exit(1) from None
    typer.echo(CALIBRATION_WARNING, err=True)
    typer.echo("已写入离线网页和同名 JSON。仅供研究和教学，不能用于诊断。")


@app.command()
def bench(
    data: Path = Path("data"),
    runs: Path = Path("runs"),
    model: str | None = typer.Option(None, help="内置名称或 模块:类名，默认考六种模型"),
    jobs: int = typer.Option(1, min=1, max=4),
    exam: bool = typer.Option(False, help="仅在主评分完成后，给六种模型一次终考评分"),
) -> None:
    """在十八个模拟世界和试验组上比较定位模型。"""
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
    from percuss.simulate import batch
    from percuss.simulate.library import SEED
    from percuss.simulate.library import build as generate_library

    with record(
        runs,
        "build",
        seed=SEED,
        patients=patients,
        jobs=jobs,
        single=single,
        physics_version=batch.PHYSICS_VERSION,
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
    from percuss.simulate import batch

    with record(
        runs,
        "train",
        jobs=jobs,
        single=single,
        epochs=10,
        max_lr=0.004,
        physics_version=batch.PHYSICS_VERSION,
    ) as timings:
        run_training(data, runs, jobs, timings, single)
