"""检验六种报警信号能否识别错误，并比较不同调温方法。"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from percuss.anatomy.sites import DETAILED
from percuss.audit import temperature
from percuss.audit.signals import SIGNALS, observations, prepare, signals_fold
from percuss.audit.temperature import Observations
from percuss.audit.worlds import WORLDS, audit_root
from percuss.infer.calibrate import fit
from percuss.infer.folds import Fold
from percuss.metrics.bootstrap import Sample, interval, weights
from percuss.metrics.classification import detailed
from percuss.run import save, write_json


def region(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用最短八成前缀产生第一名错误、范围漏掉和范围大小。"""
    order = np.argsort(-p, 1, kind="stable")
    size = (np.take_along_axis(p, order, 1).cumsum(1) < 0.8).sum(1) + 1
    rank = (order == y[:, None]).argmax(1)
    return rank > 0, rank >= size, size


def detect(
    sample: Sample, bad: np.ndarray, s: np.ndarray, threshold: np.ndarray
) -> dict:
    """同时列出检出、误报和相对自身把握新抓住或漏掉的错误。"""
    flags = s > threshold
    errors = sample.subset(bad)
    correct = sample.subset(~bad)
    aucs = {k: sample.auc(bad, s[:, j]) for j, k in enumerate(SIGNALS)}
    rates = sample.means(dict(zip(SIGNALS, flags.T, strict=True)))
    caught = errors.means(dict(zip(SIGNALS, flags[bad].T, strict=True)))
    false = correct.means(dict(zip(SIGNALS, flags[~bad].T, strict=True)))
    extra = errors.means(
        dict(zip(SIGNALS, (flags[bad] & ~flags[bad, :1]).T, strict=True))
    )
    return {
        "beats": len(bad),
        "errors": int(bad.sum()),
        "error_rate": interval(sample.mean(bad)),
        "signals": {
            key: {
                "auc": interval(aucs[key]),
                "auc_minus_entropy": interval(aucs[key] - aucs["entropy"]),
                "alarm_rate": interval(rates[key]),
                "excess": interval(rates[key] - 0.05),
                "caught": interval(caught[key]),
                "false_positive": interval(false[key]),
                "caught_minus_entropy": interval(caught[key] - caught["entropy"]),
                "additional": interval(extra[key]),
                "missed_vs_entropy": interval(
                    extra[key] - caught[key] + caught["entropy"]
                ),
            }
            for key in SIGNALS
        },
    }


def alarm_scores(
    sample: Sample, obs: Observations, thresholds: dict[str, np.ndarray]
) -> dict:
    """左右按全部心跳判定高把握错，两个部位目标仅在真实部位有细分时计数。"""
    mask = obs.known
    truth = np.searchsorted(DETAILED, obs.site[mask])
    top, miss, _ = region(obs.p[mask], truth)
    prob = obs.predicted_left
    correct = (prob >= 0.5) == obs.left
    wrong = (np.maximum(prob, 1 - prob) >= 0.8) & ~correct
    threshold = thresholds["threshold"]
    side_limit = thresholds["side_threshold"]
    side_result = detect(sample, wrong, obs.signals, side_limit)
    # 非目标还包含低把握的错误，另列真正答对的心跳中有多少被误报。
    alarms = obs.signals[correct] > side_limit[correct]
    for j, key in enumerate(SIGNALS):
        side_result["signals"][key]["alarm_among_correct"] = interval(
            sample.subset(correct).mean(alarms[:, j])
        )
    return {
        "top": detect(sample.subset(mask), top, obs.signals[mask], threshold[mask]),
        "miss": detect(sample.subset(mask), miss, obs.signals[mask], threshold[mask]),
        "side": side_result,
    }


def temperature_metrics(
    sample: Sample, obs: Observations, probs: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """先按人汇总各方法的损失、覆盖和大小，再用共同的抽样权重。"""
    mask = obs.known
    y = np.searchsorted(DETAILED, obs.site[mask])
    items = {}
    for name, values in probs.items():
        p = values[mask]
        _, miss, size = region(p, y)
        items[name + ".loss"] = -np.log(p[np.arange(len(y)), y].clip(1e-15))
        items[name + ".coverage"] = ~miss
        items[name + ".size"] = size
    return sample.subset(mask).means(items)


def temperature_summary(metrics: dict[str, np.ndarray]) -> dict:
    """所有差值先在同次重抽内计算，再取区间。"""
    results = {key: interval(v) for key, v in metrics.items()}
    controls = ["raw", "fixed_base", "fixed_other", "confidence"]
    if "pilot_loo.loss" in metrics:
        controls.append("pilot_loo")
    for control in controls:
        for stat in ("loss", "coverage", "size"):
            results[f"signals_minus_{control}.{stat}"] = interval(
                metrics["signals." + stat] - metrics[control + "." + stat]
            )
            if control == "fixed_other":
                results[f"confidence_minus_{control}.{stat}"] = interval(
                    metrics["confidence." + stat] - metrics[control + "." + stat]
                )
    return results


def pilot_temperatures(root: Path, parts: list[Fold], model: dict) -> dict:
    """模拟调温不看真人标签。真人校准对照逐人留一，每折单独评分后取平均。"""
    scores = []
    for part in parts:
        obs = observations(root, "pilot", [part])
        sample = Sample(weights(len(obs.p)), np.arange(len(obs.p)))
        _, probs = temperature.apply(obs, "pilot", [model])
        with np.load(
            root / "pilot" / f"fold-{part.number}.npz", allow_pickle=False
        ) as z:
            raw = z["x2"]
        calibrated = np.empty_like(obs.p)
        for i in range(len(raw)):
            tr = np.arange(len(raw)) != i
            c = fit(raw[tr], obs.left[tr], obs.site[tr])
            calibrated[i] = detailed(c.apply(raw[i : i + 1]))[0]
        probs["pilot_loo"] = calibrated
        item = temperature_metrics(sample, obs, probs)
        scores.append(item)
    return temperature_summary(
        {k: np.mean([s[k] for s in scores], axis=0) for k in scores[0]}
    )


def analyze(runs: Path, parts: list[Fold]) -> dict:
    """同一批 500 人重抽 2000 次。六组错误分别留出，试验组最后单算。"""
    root = audit_root(runs)
    worlds = {name: observations(root, name, parts) for name in WORLDS}
    sample = Sample(weights(500), np.repeat(np.arange(500), 40))
    models = []
    for fold in (*range(5), -1):
        models.append(temperature.learn(worlds, fold))
        print(f"调温拟合完成，排除折号 {fold}（−1 用全部模拟折）。", flush=True)
    write_json(root / "alarm/coefficients.json", models)
    results = {}
    for name, obs in worlds.items():
        threshold, probs = temperature.apply(obs, name, models[:-1])
        metrics = temperature_metrics(sample, obs, probs)
        results[name] = {
            "errors": alarm_scores(sample, obs, threshold),
            "temperature": temperature_summary(metrics),
        }
        save(root / "alarm" / name / "temperature.npz", **metrics)
        print(f"{name} 的报警和调温区间已计算。", flush=True)
    return {
        "patients": 500,
        "draws": 2000,
        "seed": 0,
        "worlds": results,
        "pilot": pilot_temperatures(root, parts, models[-1]),
    }


def alarm(data: Path, runs: Path, jobs: int, timing: dict[str, float]) -> None:
    """训练额外种子，复用各世界的预测与最近邻记录，再检验报警和调温。"""
    start = perf_counter()
    parts = prepare(data, runs, jobs)
    timing["prepare"] = perf_counter() - start
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(signals_fold, data, runs, p) for p in parts]
        for task in tasks:
            task.result()
    timing["signals"] = perf_counter() - start
    start = perf_counter()
    result = analyze(runs, parts)
    write_json(runs / "check/alarm.json", result)
    (runs / "check/alarm-tables.md").write_text(tables(result))
    timing["analyze"] = perf_counter() - start


def tables(result: dict) -> str:
    """列出各世界的六种报警和五种调温方法，每项附按人重抽的区间。"""

    def cell(item: dict) -> str:
        """把区间和点值写在一起，完整精度保留在 JSON。"""
        lo, hi = item["ci95"]
        return f"{item['estimate']:.4f} [{lo:.4f}, {hi:.4f}]"

    lines = [
        "# 报警与调温的逐项结果",
        "",
        "每格列点估计和按人配对重抽 2000 次的 95% 区间。差值为前者减后者。世界名对应第一批同名目录。左右目标的误报率只看左右答对的心跳。新增检出是该信号报警、自己的把握未报警的错误占全部目标错误的比例。",
        "",
    ]
    names = (
        "自己的把握",
        "五种子分歧",
        "早搏不像",
        "正常心跳不像",
        "两种读法不一致",
        "答案不稳",
    )
    methods = {
        "raw": "不调",
        "fixed_base": "固定，零改动",
        "fixed_other": "固定，其他世界",
        "confidence": "只随把握",
        "signals": "六个信号",
        "pilot_loo": "真人校准，留一",
    }
    for name, world in {
        **result["worlds"],
        "pilot": {"temperature": result["pilot"]},
    }.items():
        lines.extend([f"## {name}", ""])
        for target, title in (
            ("top", "第一名部位错误"),
            ("miss", "八成范围未覆盖"),
            ("side", "左右有八成把握却错"),
        ):
            if name == "pilot":
                break
            block = world["errors"][target]
            lines.extend(
                [
                    f"### {title}，{block['errors']}/{block['beats']} 拍",
                    "",
                    "| 信号 | AUC | AUC 减自己的把握 | 报警率 | 报警率减 5% | 检出率 | 新增检出 | 误报率 |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for label, k in zip(names, SIGNALS, strict=True):
                row = block["signals"][k]
                cols = (
                    "auc",
                    "auc_minus_entropy",
                    "alarm_rate",
                    "excess",
                    "caught",
                    "additional",
                    "alarm_among_correct" if target == "side" else "false_positive",
                )
                lines.append(
                    "| " + label + " | " + " | ".join(cell(row[c]) for c in cols) + " |"
                )
            lines.append("")
        lines.extend(
            [
                "### 调温",
                "",
                "| 方法 | 对数损失 | 八成覆盖率 | 范围大小 |",
                "|---|---:|---:|---:|",
            ]
        )
        t = world["temperature"]
        for k, label in methods.items():
            for prefix, title in (
                (k, label),
                ("signals_minus_" + k, "六信号减" + label),
            ):
                if prefix + ".loss" in t:
                    lines.append(
                        "| "
                        + title
                        + " | "
                        + " | ".join(
                            cell(t[prefix + "." + c])
                            for c in ("loss", "coverage", "size")
                        )
                        + " |"
                    )
        lines.append("")
    return "\n".join(lines)
