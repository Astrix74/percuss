"""用 uv run python -m checks <名称> 运行研究检查。结果写入各模块说明中的文件或终端。"""

import argparse
import os
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

for key in (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "1"


class Command(NamedTuple):
    """每条命令登记名称、帮助、执行函数和仅供它使用的参数组。"""

    name: str
    help: str
    run: Callable[[argparse.Namespace], int | None]
    options: tuple[Callable[[argparse.ArgumentParser], None], ...] = ()


def runs(parser: argparse.ArgumentParser) -> None:
    """声明本地实验目录。"""
    parser.add_argument(
        "--runs", type=Path, default=Path("runs"), help="实验目录，默认 runs。"
    )


def data(parser: argparse.ArgumentParser) -> None:
    """声明原始资料目录。"""
    parser.add_argument(
        "--data", type=Path, default=Path("data"), help="资料目录，默认 data。"
    )


def jobs(parser: argparse.ArgumentParser) -> None:
    """常规检查最多并行五个进程。"""
    parser.add_argument("--jobs", type=int, choices=range(1, 6), default=5)


def origin_jobs(parser: argparse.ArgumentParser) -> None:
    """按方法和外折分派的计算最多并行七个进程。"""
    parser.add_argument("--jobs", type=int, choices=range(1, 8), default=5)


def files(parser: argparse.ArgumentParser, *, required: bool = False) -> None:
    """声明两份公开原件，部分命令还允许用资料目录补齐路径。"""
    parser.add_argument(
        "--archive", type=Path, required=required, help="公开的真人心电图压缩包。"
    )
    parser.add_argument(
        "--diagnosis", type=Path, required=required, help="公开的诊断表。"
    )


def public(parser: argparse.ArgumentParser) -> None:
    """允许从默认资料目录读取未单独指定的原件。"""
    runs(parser)
    data(parser)
    files(parser)
    parser.set_defaults(data=None)


def source(args: argparse.Namespace) -> tuple[Path, Path]:
    """按运行指南从资料目录补齐缺省文件名。"""
    folder = (args.data or Path("data")) / "otva"
    return (
        args.archive or folder / "PVCVTRawECGData.zip",
        args.diagnosis or folder / "Diagnosis.xlsx",
    )


def record(args: argparse.Namespace, seed: int = 20261227):
    """为研究阶段记录版本、种子和耗时，生成索引和核对安装包无需导入数值库。"""
    from percuss.run import record as log
    from percuss.simulate.batch import PHYSICS_VERSION

    root = args.runs / "origin" if args.name.startswith("origin") else args.runs
    return log(
        root,
        args.name,
        jobs=getattr(args, "jobs", 1),
        seed=seed,
        physics_version=PHYSICS_VERSION,
    )


def physics(args: argparse.Namespace) -> int:
    """复核模拟波形和物理停止条件。"""
    from checks.simulation.physics import physics

    with record(args) as timing:
        return 0 if physics(args.data, args.runs, args.jobs, timing) else 1


def inference(args: argparse.Namespace) -> int:
    """复核五折模拟考试和试验组成绩。"""
    from checks.clinical.inference import inference

    with record(args) as timing:
        return 0 if inference(args.data, args.runs, timing) else 1


def audit(args: argparse.Namespace) -> None:
    """重演改变模拟条件后的误差分析。"""
    from percuss.audit.runner import audit

    with record(args) as timing:
        audit(args.data, args.runs, args.jobs, timing)


def alarm(args: argparse.Namespace) -> None:
    """核对各报警方法。"""
    from percuss.audit.alarm import alarm

    with record(args) as timing:
        alarm(args.data, args.runs, args.jobs, timing)


def results(args: argparse.Namespace) -> int:
    """从原件复算公布的成绩。"""
    from checks.clinical.results import results

    with record(args):
        return 0 if results(args.runs, *source(args)) else 1


def gap(args: argparse.Namespace) -> int:
    """比较真人与模拟部位差别。"""
    from checks.clinical.gap import gap

    with record(args):
        return 0 if gap(args.runs, *source(args), args.jobs) else 1


def three_jobs(parser: argparse.ArgumentParser) -> None:
    """控制分组和配对模拟的并行度。"""
    parser.add_argument(
        "--jobs", type=int, choices=range(1, 4), default=3, help="最多三个并行进程。"
    )


def split_unit(args: argparse.Namespace) -> None:
    """单独比较按人与按心搏分折。"""
    from checks.origin.split_unit import split_unit

    split_unit(*source(args), args.runs / "origin/split-unit", args.jobs)


def cause_options(parser: argparse.ArgumentParser) -> None:
    """躯干与心脏资料独立于真人原件，允许同时给出两个来源。"""
    from checks.cause import PARTS

    parser.add_argument(
        "--part",
        choices=tuple(PARTS),
        help="默认全部。" + "，".join(f"{key} {value}" for key, value in PARTS.items()),
    )
    three_jobs(parser)


def cause(args: argparse.Namespace) -> None:
    """用公开原件和配对模拟核对部位差别过大的原因。"""
    from checks.cause.cases import Paths
    from checks.cause.run import cause

    cause(
        Paths(args.data or Path("data"), args.runs), *source(args), args.jobs, args.part
    )


def literature(args: argparse.Namespace) -> int:
    """按命令决定是否一并核对支持向量机。"""
    from checks.clinical.literature import literature

    with record(args, 20261229):
        return (
            0
            if literature(args.runs, *source(args), args.name == "literature-svm")
            else 1
        )


def package(parser: argparse.ArgumentParser) -> None:
    """指定单人报告使用的随包流程预测。"""
    parser.add_argument(
        "--package", type=Path, help="只重算单人报告，提供随包流程的外折预测文件。"
    )


def pairs(args: argparse.Namespace) -> None:
    """互动页可复用真人数字，单人报告必须提供两份原件。"""
    from checks.clinical.pairs import generate_files

    if bool(args.archive) != bool(args.diagnosis):
        args.parser.error("请同时指定 --archive 和 --diagnosis。")
    if args.package and not args.archive:
        args.parser.error("随包流程需要两份公开原件。")
    generate_files(args.archive, args.diagnosis, args.package)


def rehearse(args: argparse.Namespace) -> None:
    """在模拟库上彩排。"""
    from checks.patients.groups import rehearse

    with record(args):
        rehearse(args.runs, args.runs / "check/patient-rehearsal.json", args.jobs)


def value(args: argparse.Namespace) -> int:
    """重算虚拟病人的价值。"""
    from checks.patients.groups import value

    with record(args):
        return (
            0
            if value(*source(args), args.runs / "check/patient-value.json", args.jobs)
            else 1
        )


def recheck(args: argparse.Namespace) -> int:
    """用另一套求解复核。"""
    from checks.patients.recheck import recheck

    with record(args):
        return (
            0
            if recheck(
                *source(args), args.runs / "check/patient-recheck.json", args.jobs
            )
            else 1
        )


def origin(args: argparse.Namespace) -> None:
    """运行可续算的起点网络比较。"""
    from checks.origin.run import origin

    with record(args, 20261230) as timing:
        origin(*source(args), args.runs / "origin", args.jobs, timing)


def shuffle(args: argparse.Namespace) -> None:
    """只运行打乱标签的检查。"""
    from checks.origin.run import shuffle_check
    from percuss.learn.records import dataset

    with record(args, 20261230):
        shuffle_check(args.runs / "origin", dataset(*source(args)), args.jobs)


def final(args: argparse.Namespace) -> None:
    """使用固定种子在全体双拍记录上选方法并训练。"""
    from checks.origin.final import final
    from percuss.learn.final import FINAL_SEED

    with record(args, FINAL_SEED):
        final(*source(args), args.runs / "origin")


def demo(args: argparse.Namespace) -> None:
    """提取小考场的随包样本。"""
    from checks.bench.demo import write_demo

    write_demo(args.runs)


def replay(parser: argparse.ArgumentParser) -> None:
    """允许额外从权重重放全部折和条件。"""
    parser.add_argument(
        "--replay", action="store_true", help="从权重重放全部折和条件。"
    )


def history(args: argparse.Namespace) -> None:
    """核对历史成绩和预测。"""
    from checks.bench.history import history

    history(args.data, args.runs, args.replay)


def simulation(parser: argparse.ArgumentParser) -> None:
    """指定五折模拟考试目录。"""
    parser.add_argument(
        "--simulation", type=Path, metavar="RUNS", help="从模拟库出卷。"
    )


def bench_v2(args: argparse.Namespace) -> None:
    """按资料来源选择考卷。"""
    from checks.bench.v2 import verify, verify_simulation

    if args.simulation and not args.archive and not args.diagnosis:
        verify_simulation(args.simulation)
    elif not args.simulation and args.archive and args.diagnosis:
        verify(args.archive, args.diagnosis)
    else:
        args.parser.error(
            "请指定 --simulation RUNS 或同时指定 --archive 和 --diagnosis。"
        )


def external_files(parser: argparse.ArgumentParser) -> None:
    """外部模型需要原件和指定版本的作者网络文件。"""
    files(parser, required=True)
    parser.add_argument(
        "--vae", type=Path, required=True, help="固定版本的作者网络文件。"
    )
    parser.add_argument(
        "--out", type=Path, help="新建汇总文件，省略时与已记录结果比较。"
    )


def external_sites(args: argparse.Namespace) -> None:
    """保护已存的汇总文件。"""
    from checks.bench.external_sites import evaluate_models

    if args.out and args.out.exists():
        args.parser.error("请指定新的输出文件。")
    evaluate_models(args.archive, args.diagnosis, args.runs, args.vae, args.out)


def simulate(parser: argparse.ArgumentParser) -> None:
    """允许重建随包模拟试题。"""
    parser.add_argument("--simulate", action="store_true", help="重建随包模拟题。")


def quiz(args: argparse.Namespace) -> int:
    """只允许明确指定一种资料来源。"""
    from checks.bench.quiz import check_public, write_examples

    if args.simulate and not args.archive and not args.diagnosis:
        write_examples()
        return 0
    if not args.simulate and args.archive and args.diagnosis:
        return check_public(args.archive, args.diagnosis)
    args.parser.error("请单独使用 --simulate，或同时指定 --archive 和 --diagnosis。")
    return 2


def reference(args: argparse.Namespace) -> None:
    """生成参考心脏。"""
    from checks.pages.reference import write_reference

    write_reference()


def explore(args: argparse.Namespace) -> None:
    """生成互动数据。"""
    from checks.pages.explore import write_explore

    write_explore()


def figures(args: argparse.Namespace) -> None:
    """重画第一阶段报告的插图。"""
    from checks.pages.figures import figures

    with record(args):
        figures(args.data, args.runs)


def paper(args: argparse.Namespace) -> None:
    """从已有汇总生成两版论文使用的数字和插图。"""
    from checks.pages.paper import generate

    try:
        generate()
    except ValueError as error:
        args.parser.error(str(error))


def catalog(args: argparse.Namespace) -> None:
    """重建两份源码速查。"""
    from checks.catalog import write_catalog

    write_catalog()


def archives(parser: argparse.ArgumentParser) -> None:
    """指定构建目录与安装了 wheel 的解释器。"""
    parser.add_argument("dist", type=Path, help="含源码包与 wheel 的目录。")
    parser.add_argument("python", type=Path, help="已安装 wheel 的 Python。")


def distribution(args: argparse.Namespace) -> None:
    """核对构建内容和安装后示例。"""
    from checks.distribution import check_archives, smoke

    check_archives(args.dist)
    smoke(args.python)
    print("源码包、安装资源和模拟示例核对通过。")


COMMANDS = (
    Command(
        "physics", "核对模拟心跳的物理计算、波形和宽度。", physics, (data, runs, jobs)
    ),
    Command(
        "inference", "核对模拟考试和真人试验组的定位成绩。", inference, (data, runs)
    ),
    Command("audit", "改变模拟条件，追查定位误差的来源。", audit, (data, runs, jobs)),
    Command("alarm", "检查哪些方法能提前识别定位错误。", alarm, (data, runs, jobs)),
    Command("results", "从公开原件复算已公布的真人成绩。", results, (public,)),
    Command("gap", "比较真人和虚拟病人的部位差别。", gap, (public, jobs)),
    Command(
        "cause", "检查模拟为何夸大右侧部位的差别。", cause, (public, cause_options)
    ),
    Command("literature", "在同一批人上比较网络和文献公式。", literature, (public,)),
    Command("literature-svm", "在文献对照中加入支持向量机。", literature, (public,)),
    Command("pairs", "生成互动页或单人报告的部位比较表。", pairs, (files, package)),
    Command("value-rehearsal", "用虚拟病人彩排样本量比较。", rehearse, (runs, jobs)),
    Command("value", "估计虚拟病人相当于多少位真人。", value, (public, jobs)),
    Command(
        "value-recheck",
        "用另一种求解和随机网络复核样本量比较。",
        recheck,
        (public, jobs),
    ),
    Command(
        "origin",
        "用交叉验证比较真人训练的起点网络和对照。",
        origin,
        (public, origin_jobs),
    ),
    Command(
        "origin-shuffle",
        "打乱训练标签，复核起点网络的对照成绩。",
        shuffle,
        (public, origin_jobs),
    ),
    Command(
        "split-unit",
        "比较按人与按心搏分折的部位准确率。",
        split_unit,
        (public, three_jobs),
    ),
    Command("origin-final", "用全部双拍记录挑选并训练随包模型。", final, (public,)),
    Command("bench-demo", "从模拟考试提取小考场的示例。", demo, (runs,)),
    Command(
        "bench-history",
        "核对六种内置模型的历史成绩和预测。",
        history,
        (data, runs, replay),
    ),
    Command(
        "bench-v2",
        "从真人原件或模拟库重算第二版考场成绩。",
        bench_v2,
        (files, simulation),
    ),
    Command(
        "external-sites",
        "按第二版考场规则评测外部部位模型。",
        external_sites,
        (runs, external_files),
    ),
    Command("quiz", "重建模拟试题或核对真人试题成绩。", quiz, (files, simulate)),
    Command("reference", "生成两张网页共用的参考心脏。", reference),
    Command("explore", "生成互动页的波形和定位答案。", explore),
    Command("figures", "重画第一阶段报告的插图。", figures, (data, runs)),
    Command("paper", "从已有汇总生成双语论文的数字和插图。", paper),
    Command("catalog", "从源码说明更新两份文件与类速查。", catalog),
    Command(
        "distribution", "核对源码包、安装资源和仓库外示例。", distribution, (archives,)
    ),
)


def parser() -> argparse.ArgumentParser:
    """只给各子命令添加登记过的参数，禁止把参数前缀当作完整名称。"""
    root = argparse.ArgumentParser(
        prog="uv run python -m checks",
        description="选择要复算的研究结果或要生成的文件。",
        allow_abbrev=False,
    )
    commands = root.add_subparsers(
        dest="name", required=True, metavar="名称", title="可用命令"
    )
    for command in COMMANDS:
        sub = commands.add_parser(
            command.name,
            help=command.help,
            description=command.help,
            allow_abbrev=False,
        )
        for option in command.options:
            option(sub)
        sub.set_defaults(run=command.run, parser=sub)
    return root


def main(argv: list[str] | None = None) -> int:
    """分派一条命令，未通过时保留命令给出的非零退出码。"""
    args = parser().parse_args(argv)
    if (
        args.name != "cause"
        and getattr(args, "data", None)
        and getattr(args, "archive", None)
        and args.diagnosis
    ):
        args.parser.error("已指定两份原件，无需同时指定 --data。")
    return args.run(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
