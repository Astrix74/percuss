"""只读五折模拟考试与五个正式网络，复核分组、误差、覆盖和真人留一成绩。

运行 uv run python -m checks inference 写入 runs/check/inference.json。
"""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_file

from checks.clinical.v2 import compare_v2, print_v2
from checks.report import Check, report
from percuss.anatomy.sites import DETAILED, NAMES
from percuss.data.pilot import Pilot, read_pilot
from percuss.infer.calibrate import PilotScores, compare_sinus, evaluate
from percuss.infer.folds import pilot_inputs, split_cases, training_directory
from percuss.infer.network import network, probabilities
from percuss.simulate import batch
from percuss.simulate.library import PhysicsFailed, assignments, current_library


def simulation(
    probability: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    position: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """用最高概率块中心计算毫米误差，逐例统计累计八成的最小集合是否命中。"""
    order = np.argsort(-probability, axis=1, kind="stable")
    distance = np.linalg.norm(centers[order[:, 0]] - position, axis=1)
    cumulative = np.cumsum(np.take_along_axis(probability, order, axis=1), axis=1)
    sizes = (cumulative < 0.8).sum(axis=1) + 1
    rank = (order == labels[:, None]).argmax(axis=1)
    return distance, rank < sizes


def summarize(distance: np.ndarray, covered: np.ndarray) -> dict[str, float]:
    """分折、全体和独立第二十颗 CT 用同一口径汇总。"""
    return {
        "median_mm": float(np.median(distance)),
        "coverage": float(np.mean(covered)),
        "patients": len(distance) // 40,
    }


def exams(
    directory: Path, size: int, strength: int, use_sinus: bool
) -> tuple[dict[str, float], dict]:
    """对照固定的案例表核验留出集合，按原始起点合并五折。"""
    cases = assignments(size)
    hearts = np.array([case.heart for case in cases])
    torsos = np.array([case.torso for case in cases])
    groups = {}
    distances = []
    covers = []
    independent = []
    for fold in range(5):
        with np.load(directory / f"fold-{fold}/exam.npz", allow_pickle=False) as item:
            training, test = split_cases(hearts, torsos, fold)
            if not (
                np.array_equal(item["training"], training)
                and np.array_equal(item["exam"], test)
                and np.array_equal(item["heart"], hearts[test])
                and np.array_equal(item["torso"], torsos[test])
                and len(item["labels"]) == 4000
                and int(item["strength"]) == strength
                and bool(item["use_sinus"]) == use_sinus
                and str(item["physics_version"]) == batch.PHYSICS_VERSION
            ):
                raise ValueError(f"第 {fold} 折的考试数据与分组或误差档不符")
            distance, covered = simulation(
                item["probability"], item["labels"], item["centers"], item["position"]
            )
            groups[f"fold_{fold}"] = summarize(distance, covered)
            distances.append(distance)
            covers.append(covered)
            independent.append(np.repeat(hearts[test] == "ct20", 40))
    total_distance = np.concatenate(distances)
    total_covered = np.concatenate(covers)
    keep = np.concatenate(independent)
    groups["ct20"] = summarize(total_distance[keep], total_covered[keep])
    for name, row in groups.items():
        print(
            f"{name}  {row['patients']} 人，误差中位数 {row['median_mm']:.3f} mm，八成范围覆盖 {row['coverage']:.2%}"
        )
    return summarize(total_distance, total_covered), groups


def score_models(
    directory: Path, pilot: Pilot, use_sinus: bool, strength: int
) -> PilotScores:
    """核对版本和输入后对五个网络取平均，试验组的校准参数重新逐人留一拟合。"""
    with np.load(directory / "ensemble/calibration.npz", allow_pickle=False) as info:
        if (
            str(info["physics_version"]) != batch.PHYSICS_VERSION
            or bool(info["use_sinus"]) != use_sinus
            or int(info["strength"]) != strength
        ):
            raise ValueError("模型与物理版本、输入或误差档不符")
    inputs = pilot_inputs(pilot, use_sinus)
    outputs = []
    for seed in range(5):
        model = network()
        model.load_state_dict(
            load_file(str(directory / "ensemble" / f"model-{seed}.safetensors"))
        )
        outputs.append(probabilities(model.eval(), inputs))
    return evaluate(np.mean(outputs, axis=0), pilot)


def criteria(summary: dict, metrics: dict) -> list[Check]:
    """物理未通过时仍展示相同标准，未运行项不填入任何旧版成绩。"""
    return [
        Check("模拟定位误差中位数", summary.get("median_mm"), "≤", 12, " mm"),
        Check("模拟八成范围实际覆盖", summary.get("coverage"), "≥", 0.75, "%"),
        Check("试验组左右 AUC（留一校准）", metrics.get("auc"), "≥", 0.80),
        Check(
            "试验组左右对数损失",
            metrics.get("side_loss"),
            "<",
            metrics.get("side_prior"),
        ),
        Check(
            "试验组部位对数损失",
            metrics.get("site_loss"),
            "<",
            metrics.get("site_prior"),
        ),
    ]


def inference(data: Path, runs: Path, timing: dict[str, float]) -> bool:
    """考试与试验组都重新计分，不使用全体拟合的校准参数给试验组打分。"""
    import torch

    torch.set_num_threads(1)
    start = perf_counter()
    try:
        root, config = current_library(runs)
    except PhysicsFailed as reason:
        print(f"{reason}。未读取模型或执行推断评分。")
        return report(
            "inference",
            runs,
            criteria({}, {}),
            physics_version=batch.PHYSICS_VERSION,
            skipped=True,
            reason=str(reason),
        )
    size = config["patients"]
    use_sinus = config["use_sinus"]
    directory = training_directory(root, size, use_sinus)
    selection = json.loads((directory / "selection.json").read_text())
    if (
        selection["physics_version"] != batch.PHYSICS_VERSION
        or selection["use_sinus"] != use_sinus
        or selection["selected_on"] != size
    ):
        raise ValueError("选档记录与物理版本、输入或人数不符")
    strength = selection["strength"]
    summary, groups = exams(directory, size, strength, use_sinus)
    timing["simulation"] = perf_counter() - start
    start = perf_counter()
    pilot = read_pilot(data, runs)
    main = score_models(directory, pilot, use_sinus, strength)
    metrics, confusion = main.metrics, main.confusion
    v2 = compare_v2(main, pilot)
    paired = None
    if use_sinus:
        control = score_models(directory / "pvc-only", pilot, False, strength)
        paired = compare_sinus(main, control, pilot)
    timing["pilot"] = perf_counter() - start
    rows = criteria(summary, metrics)
    names = [NAMES[i] for i in DETAILED]
    print(
        f"试验组 {metrics['patients']} 人，有细分部位 {metrics['detailed']} 人，未校准 AUC {metrics['raw_auc']:.6f}。"
    )
    passed = report(
        "inference",
        runs,
        rows,
        physics_version=batch.PHYSICS_VERSION,
        library_directory=root.name,
        model_directory=directory.name,
        use_sinus=use_sinus,
        sinus_comparison=paired,
        v2_comparison=v2,
        patients=size,
        groups=groups,
        simulation=summary,
        pilot=metrics,
        sites=names,
        confusion=confusion.tolist(),
        selection=selection,
    )
    print_v2(v2)
    print(
        f"“左右加人数”部位对数损失 {metrics['site_side_counts']:.6f}，"
        f"模型减去该对照为 {metrics['site_difference']:+.6f}。"
        f"按病人配对重抽 {metrics['bootstrap_samples']} 次，"
        f"95% 区间为 [{metrics['site_difference_ci95_low']:+.6f}, "
        f"{metrics['site_difference_ci95_high']:+.6f}]。此项不影响通过判定。"
    )
    if paired is not None:
        print("正常心跳配对比较，差值为主模型减只看早搏。此项不影响通过判定。")
        print("| 指标 | 病人数 | 主模型 | 只看早搏 | 差值 | 95% 区间 |")
        print("|---|---:|---:|---:|---:|---|")
        for key, name in (
            ("auc", "左右 AUC"),
            ("side_loss", "左右对数损失"),
            ("site_loss", "部位对数损失"),
        ):
            item = paired[key]
            low, high = item["ci95"]
            print(
                f"| {name} | {item['patients']} | {item['main']:.6f} | {item['pvc_only']:.6f} | {item['difference']:+.6f} | [{low:+.6f}, {high:+.6f}] |"
            )
    else:
        print("正常心跳未达标，主模型只看早搏，本次不作重复对照。")
    print("部位混淆计数，行为真实部位，列为预测第一名。")
    print(" ".join(names))
    for name, counts in zip(names, confusion):
        print(name, *counts)
    return passed
