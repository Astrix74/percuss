"""在原五折考试上比较六种报警信号，额外种子只用于分歧。"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from percuss.anatomy.sites import DETAILED
from percuss.audit import temperature
from percuss.audit.mismatch import Sample, interval, side, unit, wave_batch, weights
from percuss.audit.temperature import Observations
from percuss.audit.worlds import (
    ANGLES,
    WORLDS,
    Fold,
    audit_root,
    folds,
    inputs,
    require_identical,
    verify_zero,
)
from percuss.data.pilot import read_pilot
from percuss.infer.calibrate import detailed, fit, left_score
from percuss.infer.library import current_library, load_library
from percuss.infer.training import exam_inputs, pilot_inputs
from percuss.run import save, write_json

if TYPE_CHECKING:
    from torch.nn import Module


def seed_files(runs: Path, fold: int) -> dict[int, Path]:
    """每折四个新种子单独存放，不把原权重交给训练函数。"""
    root = audit_root(runs) / "alarm" / "seeds"
    return {
        i: root / f"fold-{fold}-seed-{i}.safetensors"
        for i in range(200 + 10 * fold, 204 + 10 * fold)
    }


def train_fold(runs: Path, part: Fold) -> None:
    """沿用原折训练人群、分块和十轮双心跳训练设置。"""
    from percuss.infer.network import train

    paths = seed_files(runs, part.number)
    if all(p.is_file() for p in paths.values()):
        return
    tr = part.training
    with np.load(part.folder / "atlas.npz", allow_pickle=False) as a:
        np.testing.assert_array_equal(a["train"], tr)
        np.testing.assert_array_equal(a["centers"], part.centers)
        y = a["labels"][tr].ravel()
    library = load_library(current_library(runs)[0])
    x = inputs(library.ectopic[tr], library.sinus[tr])
    del library
    for seed, path in paths.items():
        train(x, y, seed, 2, True, path)


def prepare(data: Path, runs: Path, jobs: int) -> list[Fold]:
    """先复核原始概率，再按折并行，折内顺序训练四个种子。"""
    parts = folds(runs)
    verify_zero(data, runs, parts, jobs)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(train_fold, runs, p) for p in parts]
        for task in tasks:
            task.result()
    return parts


SIGNALS = (
    "entropy",
    "disagreement",
    "pvc_distance",
    "sinus_distance",
    "neighbors",
    "instability",
)


def entropy(p: np.ndarray) -> np.ndarray:
    """部位概率越分散，熵越大。"""
    return -(p * np.log(p + 1e-12)).sum(-1)


def disagreement(p: np.ndarray) -> np.ndarray:
    """五个种子各自先归一到十一部位，再计算平均分布的熵减平均熵。"""
    return entropy(p.mean(0)) - entropy(p).mean(0)


def neighbor_signal(
    x: np.ndarray, bank: np.ndarray, labels: np.ndarray, p: np.ndarray
) -> np.ndarray:
    """分批穷举本折训练库中的细分部位，比较相关最高的 64 拍与网络的总变差距离。"""
    import torch

    b = torch.from_numpy(bank)
    q = torch.from_numpy(unit(x[:, :8]))
    nearest = torch.cat([(v @ b.T).topk(64, 1).indices for v in q.split(128)]).numpy()
    counts = np.stack([np.bincount(labels[t], minlength=11) for t in nearest])
    return np.abs(counts / 64 - p).sum(1) / 2


def unstable(model: "Module", x: np.ndarray, p: np.ndarray, fold: int) -> np.ndarray:
    """原模型固定，同一折的不同世界用相同的 32 组一倍模拟误差。"""
    import torch

    from percuss.infer.network import BUMPS, probabilities

    g = torch.Generator().manual_seed(fold)
    values = torch.from_numpy(x.astype(np.float32))
    change = np.zeros(len(x))
    for _ in range(32):
        mix = torch.eye(8) + 0.2 * torch.randn(len(x), 8, 8, generator=g)
        mixed = torch.cat((mix @ values[:, :8], mix @ values[:, 8:]), 1)
        augmented = mixed + 0.3 * (torch.randn(len(x), 16, 9, generator=g) @ BUMPS)
        q = detailed(probabilities(model, augmented.numpy()))
        change += np.abs(q - p).sum(1) / 2
    return change / 32


def signals_fold(data: Path, runs: Path, part: Fold) -> None:
    """预测沿用原模型，四个新模型仅进分歧。命名世界复用零改动信号。"""
    import torch
    from safetensors.torch import load_file

    from percuss.infer.network import network, probabilities

    torch.set_num_threads(1)
    root = audit_root(runs)
    f = part.number
    models = []
    for weight in (part.weight, *seed_files(runs, f).values()):
        model = network()
        model.load_state_dict(load_file(str(weight)))
        models.append(model.eval())
    lib = load_library(current_library(runs)[0])
    sites = lib.site[part.training].ravel()
    known = np.isin(sites, DETAILED)
    bank = unit(lib.ectopic[part.training])[known]
    labels = np.searchsorted(DETAILED, sites[known])
    del lib
    pilot = read_pilot(data, runs)
    for name in (*WORLDS, "pilot"):
        if name in ANGLES:
            continue
        dest = root / "alarm" / name / f"fold-{f}.npz"
        if dest.exists():
            continue
        if name == "pilot":
            x = pilot_inputs(pilot, True)
            site, left = pilot.site, pilot.left
        else:
            waves = wave_batch(root, name, part)
            x = exam_inputs(inputs(waves["ectopic"], waves["sinus"]), f, True)
            site = waves["site"].ravel()
            left = side(site)
        with np.load(root / name / f"fold-{f}.npz", allow_pickle=False) as previous:
            raw = previous["x2"]
            require_identical(probabilities(models[0], x), raw, f)
            p = detailed(raw)
            pvc = 1 - previous["near"]
            sinus = 1 - previous["sinus"]
            if name != "pilot":
                sinus = np.repeat(sinus, 40)
        stack = np.stack([p, *[detailed(probabilities(m, x)) for m in models[1:]]])
        signals = np.column_stack(
            [
                entropy(p),
                disagreement(stack),
                pvc,
                sinus,
                neighbor_signal(x, bank, labels, p),
                unstable(models[0], x, p, f),
            ]
        )
        if not np.isfinite(signals).all():
            raise ValueError("报警信号中出现非有限值")
        save(
            dest,
            p=p,
            signals=signals,
            site=site,
            left=left,
            predicted_left=left_score(raw),
            fold=np.full(len(p), f),
        )
        print(f"第 {f} 折 {name} 的六种信号已计算。", flush=True)


def observations(root: Path, name: str, parts: list[Fold]) -> Observations:
    """接回第一批的命名真值，其他世界直接合并各折，不平均概率。"""
    rows = []
    for part in parts:
        source = "base" if name in ANGLES else name
        with np.load(
            root / "alarm" / source / f"fold-{part.number}.npz", allow_pickle=False
        ) as z:
            row = dict(z)
        if name in ANGLES:
            row["site"] = wave_batch(root, name, part)["site"].ravel()
        rows.append(row)
    return Observations(**{k: np.concatenate([r[k] for r in rows]) for k in rows[0]})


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
    """训练额外种子，复用第一批考试与最近邻记录，再检验报警和调温。"""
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
