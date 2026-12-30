"""执行指定的研究检查，任一项目未通过时返回非零退出码。"""

import os

for key in (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "1"

import argparse
from pathlib import Path
from time import perf_counter

from checks.comparison import GROUPS, SINUS_LEADS, cohort
from checks.physics import physical
from checks.plots import sheets
from checks.report import Check, report
from percuss.data.pilot import pilot_ids, read_pilot
from percuss.run import record
from percuss.simulate import batch
from percuss.simulate.batch import prepare_models
from percuss.sources import HEARTS


def requirements(values: dict[str, float]) -> list[Check]:
    """把物理对照和波形指标与 docs/specs/physics.md 中的阈值逐项比较。"""
    rows = [
        Check("球体对解析解", values["sphere"], "≤", 0.01, "%"),
        Check("边界元对体积法（最大）", values["volume"], "≤", 0.10, "%"),
        Check("刚体旋转后心电图变化", values["rotation"], "≤", 0.01, "%"),
    ]
    for name, _, sign in SINUS_LEADS:
        direction = "向上" if sign > 0 else "向下"
        rows.append(
            Check(
                f"正常心跳 {name} {direction}",
                values["sinus_" + name],
                "≥",
                0.75,
                "%",
                "sinus",
            )
        )
    for label, key in (
        ("右室流出道 V1 向下", "rv_down"),
        ("右室流出道 II、III、aVF 向上", "rv_up"),
        ("左冠窦 V1 的 R 波占比更高", "lcc"),
        ("心尖 II、III、aVF 向下", "apex"),
        ("左束支阻滞方向及增宽 ≥ 30 ms", "left"),
        ("右束支阻滞末段及增宽 ≥ 30 ms", "right"),
    ):
        rows.append(Check(label, values[key], "≥", 0.9, "%"))
    for name, key, limit in zip(
        ("右侧早搏", "左侧早搏", "正常心跳"), GROUPS, (0.85, 0.90, 0.70)
    ):
        correlation = "sinus" if key == "sinus" else "required"
        width = "sinus" if key == "sinus" else "pvc_width"
        rows.extend(
            (
                Check(
                    name + "相关", values[key + "_corr"], "≥", limit, group=correlation
                ),
                Check(name + "宽度差", values[key + "_width"], "≤", 12, " ms", width),
            )
        )
    return rows


def physics(data: Path, runs: Path, jobs: int, timing: dict[str, float]) -> bool:
    """物理检查保留每项原始判定，另行决定能否继续和主模型输入。"""
    start = perf_counter()
    prepare_models(data, runs, list(HEARTS), jobs)
    timing["anatomy"] = perf_counter() - start
    start = perf_counter()
    pilot = read_pilot(data, runs)
    # 按固定试验名单中的位置复核未检出的四人。
    order = pilot_ids()
    excluded = {order[i] for i in (1, 12, 27, 48)}
    split_ok = bool(set(pilot.excluded) == excluded and len(pilot.ids) == 80)
    sheets(runs)
    timing["pilot"] = perf_counter() - start
    start = perf_counter()
    base = physical(data, runs)
    timing["physical"] = perf_counter() - start
    start = perf_counter()
    base.update(cohort(data, runs, jobs, pilot))
    timing["cohort"] = perf_counter() - start
    rows = requirements(base)
    rows.insert(
        0,
        Check(
            "试验分拍与原结果一致",
            84 - len(set(pilot.excluded) ^ excluded),
            "=",
            84,
            " 人",
        ),
    )
    eligible = split_ok and all(row.passed for row in rows if row.group == "required")
    sinus = all(row.passed for row in rows if row.group == "sinus")
    if eligible and any(not row.passed for row in rows if row.group == "pvc_width"):
        print("早搏宽度差超过 12 ms，记为未通过，按协议仍可建库和训练。", flush=True)
    if eligible and not sinus:
        print("正常心跳未达标，主模型只看早搏。", flush=True)
    return report(
        "physics",
        runs,
        rows,
        physics_version=batch.PHYSICS_VERSION,
        eligible=eligible,
        use_sinus=sinus,
        hearts=len(HEARTS),
        patients=520,
        torsos=26,
        seed=20261227,
    )


def main() -> int:
    """解析检查参数并记录运行环境，未通过时返回非零。"""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "physics",
            "inference",
            "audit",
            "alarm",
            "results",
            "gap",
            "figures",
            "literature",
            "literature-svm",
            "value-rehearsal",
            "value",
            "value-recheck",
            "origin",
            "origin-shuffle",
            "origin-final",
        ],
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--jobs", type=int, choices=range(1, 8), default=5)
    parser.add_argument("--archive", type=Path, help="公开的真人心电图压缩包。")
    parser.add_argument("--diagnosis", type=Path, help="公开的诊断表。")
    args = parser.parse_args()
    if not args.stage.startswith("origin") and args.jobs > 5:
        parser.error("只有 origin 阶段允许使用六或七个进程。")
    if args.stage == "origin-final":
        from percuss.learn.final import FINAL_SEED

        seed = FINAL_SEED
    elif args.stage.startswith("origin"):
        seed = 20261230
    else:
        seed = 20261229 if args.stage.startswith("literature") else 20261227
    with record(
        args.runs / "origin" if args.stage.startswith("origin") else args.runs,
        args.stage,
        jobs=1 if args.stage == "origin-final" else args.jobs,
        seed=seed,
        physics_version=batch.PHYSICS_VERSION,
    ) as timing:
        if args.stage == "figures":
            from checks.figures import figures

            figures(args.data, args.runs)
            return 0
        if args.stage == "value-rehearsal":
            from checks.patient_groups import rehearse

            rehearse(args.runs, args.runs / "check/patient-rehearsal.json", args.jobs)
            return 0
        if args.stage in (
            "results",
            "gap",
            "literature",
            "literature-svm",
            "value",
            "value-recheck",
            "origin",
            "origin-shuffle",
            "origin-final",
        ):
            source = args.data / "otva"
            archive = args.archive or source / "PVCVTRawECGData.zip"
            diagnosis = args.diagnosis or source / "Diagnosis.xlsx"
            if args.stage == "origin-final":
                from checks.origin_final import final

                final(archive, diagnosis, args.runs / "origin")
                return 0
            if args.stage == "origin-shuffle":
                from checks.origin import shuffle_check
                from percuss.learn.records import dataset

                shuffle_check(
                    args.runs / "origin", dataset(archive, diagnosis), args.jobs
                )
                return 0
            if args.stage == "origin":
                from checks.origin import origin

                origin(archive, diagnosis, args.runs / "origin", args.jobs, timing)
                return 0
            if args.stage == "value-recheck":
                from checks.patient_recheck import recheck

                out = args.runs / "check/patient-recheck.json"
                return 0 if recheck(archive, diagnosis, out, args.jobs) else 1
            if args.stage == "value":
                from checks.patient_groups import value

                out = args.runs / "check/patient-value.json"
                return 0 if value(archive, diagnosis, out, args.jobs) else 1
            if args.stage in ("literature", "literature-svm"):
                from checks.literature import literature

                ok = literature(
                    args.runs, archive, diagnosis, args.stage == "literature-svm"
                )
                return 0 if ok else 1
            if args.stage == "gap":
                from checks.gap import gap

                files = (args.runs, archive, diagnosis)
                return 0 if gap(*files, args.jobs) else 1
            from checks.results import results

            return 0 if results(args.runs, archive, diagnosis) else 1
        if args.stage == "alarm":
            from percuss.audit.alarm import alarm

            alarm(args.data, args.runs, args.jobs, timing)
            return 0
        if args.stage == "audit":
            from percuss.audit.runner import audit

            audit(args.data, args.runs, args.jobs, timing)
            return 0
        if args.stage == "inference":
            from checks.inference import inference

            return 0 if inference(args.data, args.runs, timing) else 1
        return 0 if physics(args.data, args.runs, args.jobs, timing) else 1


if __name__ == "__main__":
    raise SystemExit(main())
