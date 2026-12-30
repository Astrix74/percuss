"""在双重解剖留出上逐模型评分，汇总训练波动及置信度和先验的独立对照。"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from checks import transfer as tr
from checks.bench.external_sites import diagnostics
from checks.transfer_lock import ROOT, check_files, save, utc
from checks.transfer_models import (
    ARMS,
    FAMILIES,
    calibrate,
    cnn_from,
    fit_model,
    seeds,
    transforms,
)
from checks.transfer_run import (
    RUNS,
    array_hash,
    fold_data,
    predict_shuffled,
    require,
    verify_old,
    zero_normal,
)
from percuss.bench.baselines import clinical
from percuss.infer.network import probabilities
from percuss.metrics.classification import side_and_counts
from percuss.run import save as save_arrays
from percuss.simulate.library import current_library, load_library

BASE = ROOT / "private/01-partition"
HISTORY = Path("docs/research/external-sites.json")
VARIABLES = ("T", "S", "W", "hit", "top3", "known_hit", "side_hit")
PAIRED = (
    "gain_T",
    "gain_S",
    "gain_W",
    "hit_change",
    "top3_change",
    "known_hit_change",
    "side_hit_change",
)


def trial_id(fold: int, method: str, seed: int) -> str:
    """独立标识每次拟合。真人训练用负一折。"""
    return f"{'dev' if fold == -1 else f'f{fold}'}-{method}-{seed}"


def load(path: Path) -> dict[str, np.ndarray]:
    """只读无对象数组。"""
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def sensitivity(
    case: np.ndarray, cell: np.ndarray, exam: np.ndarray, train: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """剔除曾在任何一折训练的模拟实现，在每个解剖格内保留四个重复。"""
    keep = ~np.isin(exam, train)
    unique = cell[keep]
    require(
        len(keep) == 500 and np.array_equal(np.bincount(unique), np.full(100, 4)),
        "严格子集组成不符",
    )
    rows = keep[case]
    return rows, np.unique(case[rows], return_inverse=True)[1], unique


def individual(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """逐题损失及命中指示量，允许随后对相同病例做成对差。"""
    p = tr.normalize(p)
    order = np.argsort(-p, axis=1, kind="stable")
    first = order[:, 0] == y
    top = (order[:, :3] == y[:, None]).any(axis=1)
    same = tr.LEFT[None, :] == tr.LEFT[y, None]
    mass = (same * p).sum(1)
    known = (np.where(same, p, -1).argmax(1) == y) & (mass > 0)
    side = (p[:, tr.LEFT].sum(1) >= 0.5) == tr.LEFT[y]
    return np.column_stack([tr.losses(y, p), first, top, known, side])


def aggregate(y: np.ndarray, answers: list[np.ndarray]) -> np.ndarray:
    """每个模型先计分，随后同一患者只留一行平均分。"""
    return np.mean([individual(y, p) for p in answers], axis=0)


def change(
    y: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    case: np.ndarray | None = None,
    cell: np.ndarray | None = None,
) -> dict:
    """损失取基准减干预，命中取干预减基准，正值均表示改善。"""
    gain = (after - before) / len(y)
    gain[:, :3] *= -1
    if case is not None and cell is not None:
        return tr.estimate(tr.collapse(gain, case), cell, PAIRED)
    result = tr.estimate(gain, y, PAIRED)
    result["net_hits"] = {
        key: float((after[mask, 3] - before[mask, 3]).sum())
        for key, mask in (
            ("LC", y == 6),
            ("others", y != 6),
            ("left", y < 5),
            ("right", y >= 5),
        )
    }
    return result


def historical(
    name: str, dataset: str, y: np.ndarray, p: np.ndarray, score: dict
) -> int:
    """同时检查历史类别明细与诊断。"""
    old = json.loads(HISTORY.read_text())["scores"][dataset][name]
    return verify_old(old["metrics"], score["v2"]) + verify_old(
        old["diagnostics"], diagnostics(y, p)
    )


def fit_job(job: tuple[Path, int, str, int]) -> str:
    """一个进程只拟合本轮指定的一份训练数据，保存全部答卷和训练轨迹。"""
    private, f, family, seed = job
    torch.set_num_threads(1)
    tag = trial_id(f, family, seed)
    save(private / (tag + ".start.json"), {"start": utc(), "id": tag})
    r = load(BASE / "clinical.npz")
    s = load(private / f"bank{f}.npz") if f >= 0 else {}
    x, y = (s["train_x"], s["train_y"]) if f >= 0 else (r["dev_x"], r["dev_y"])
    reused = f == 0 and family == "single-cnn" and seed == 10
    start = monotonic()
    if reused:
        net = cnn_from(BASE / "cnn.safetensors")
        record = json.loads((ROOT / "rounds/01-partition/audit.json").read_text())
        info = {
            "cross_entropy": record["training_cross_entropy"],
            "parameters": record["parameters"],
        }

        def existing(waves: np.ndarray) -> np.ndarray:
            """核对原实例，使用同一权重预测开发样本。"""
            return probabilities(net, zero_normal(waves))

        predict = existing
        elapsed = record["train_seconds"]
    else:
        predict, info = fit_model(
            family, x[:, :8], y, seed, private / (tag + ".safetensors")
        )
        elapsed = monotonic() - start
    key = 10 * max(0, f)
    test = predict_shuffled(predict, r["test_x"][:, :8], 992 + key)
    alt = predict_shuffled(predict, r["test_x"][:, :8], 1719 + key)
    require(np.max(abs(test - alt)) <= 1e-6, "重排改变预测")
    if f >= 0:
        dev = predict_shuffled(predict, r["dev_x"][:, :8], 993 + key)
        sim = predict_shuffled(predict, s["sim_x"][:, :8], 991 + key)
        beta, h = calibrate(dev, r["dev_y"])
        if reused:
            old = load(BASE / "answers.npz")
            require(
                np.array_equal(old["simulation"], sim)
                and np.array_equal(old["otva"], test),
                "首轮权重未逐位重现",
            )
        values = {"test": test, "dev": dev, "sim": sim}
    else:
        beta, h = None, None
        values = {"test": test}
    replay = {}
    if f in (-1, 0) and seed == seeds(family)[0]:
        name = ("simulation-" if f >= 0 else "real-") + family
        replay["clinical"] = historical(
            name, "otva", r["test_y"], test, tr.score_metrics(r["test_y"], test)
        )
        if f >= 0:
            replay["sim"] = historical(
                name,
                "simulation",
                s["sim_y"],
                values["sim"],
                tr.score_metrics(s["sim_y"], values["sim"]),
            )
    save_arrays(private / (tag + ".npz"), **values)
    save(
        private / (tag + ".json"),
        {
            "id": tag,
            "family": family,
            "fold": f,
            "seed": seed,
            "reused": reused,
            "training_n": len(y),
            "training_sha256": array_hash(x[:, :8]),
            "train_seconds": elapsed,
            "predict_order_max": float(np.max(abs(test - alt))),
            "training": info,
            "historical": replay,
            "beta": beta,
            "within": h,
            "prediction_hashes": {k: array_hash(v) for k, v in values.items()},
            "end": utc(),
        },
    )
    print("Fit complete", tag, round(elapsed, 2), flush=True)
    return tag


def fixed_references(r: dict, prior: np.ndarray, private: Path) -> dict:
    """单列原五网络、开发频率与 V2 参照，禁止用这些网络考模拟卷。"""
    y = r["test_y"]
    freq = np.tile(prior, (len(y), 1))
    x = r["test_x"]
    values = {
        "real-frequency": freq,
        "real-v2-frequency": side_and_counts(freq, clinical("v2", "side", x)[:, 0]),
        "cnn": clinical("cnn", "site11", x),
        "cnn-calibrated": clinical("cnn-calibrated", "site11", x),
    }
    result = {}
    for name, p in values.items():
        score = tr.score_metrics(y, p)
        result[name] = {
            "score": score,
            "checks": historical(name, "otva", y, p, score),
            "loss": tr.estimate(tr.losses(y, p) / len(y), y, tr.COMPONENTS),
        }
    save_arrays(private / "anchors.npz", **values)
    return result


def summary_metrics(y: np.ndarray, p: list[np.ndarray]) -> dict:
    """描述模型级分数的算术平均和跨拟合范围，分母保持临床人或模拟拍。"""
    rows = [tr.score_metrics(y, x) for x in p]
    result = {}
    for name in (
        "accuracy",
        "log_loss",
        "top3",
        "coverage80",
        "size80",
        "claimed80",
        "answer_rate",
        "macro_recall",
        "zero_hits",
        "top_ece10",
        "brier",
        "mean_confidence",
        "known_side_loss",
        "known_side_correct",
        "side_from_site_correct",
        "zero_true",
        "zero_side",
    ):
        a = np.array([row[name] if name in row else row["v2"][name] for row in rows])
        result[name] = {
            "mean": float(a.mean()),
            "min": float(a.min()),
            "max": float(a.max()),
        }
    result["hits"] = np.mean(
        [[m["correct"] for m in row["v2"]["per_class"].values()] for row in rows],
        axis=0,
    ).tolist()
    result["choices"] = np.mean([row["choices"] for row in rows], axis=0).tolist()
    return result


def pooled_design(private: Path) -> dict:
    """五折合并时给模拟实现和解剖格加互异编号，保留严格子集。"""
    banks = [load(private / f"bank{i}.npz") for i in range(5)]
    case = np.concatenate([100 * i + b["case"] for i, b in enumerate(banks)])
    cell = np.concatenate([20 * i + b["cell"] for i, b in enumerate(banks)])
    exam = np.concatenate([b["exam_idx"] for b in banks])
    train = np.concatenate([b["train_idx"] for b in banks])
    require(len(np.unique(exam)) == 500, "考试组合编号重复")
    mask, cid, strata = sensitivity(case, cell, exam, train)
    return {
        "case": case,
        "cell": cell,
        "keep": mask,
        "cid": cid,
        "strata": strata,
        "ys": np.concatenate([b["sim_y"] for b in banks]),
    }


def paired_stats(
    y: np.ndarray, before: np.ndarray, after: np.ndarray, level: float
) -> dict:
    """条件损失下降的同时区间，临床分母始终按患者计。"""
    x = (before[:, 2] - after[:, 2])[:, None] / len(y)
    return tr.interval(x, y, level)[0]


def summarize(private: Path, folder: Path, tags: list[str]) -> None:
    """整合折内种子，再比较控制信息条件下的配对估计。"""
    r = load(BASE / "clinical.npz")
    y = r["test_y"]
    prior = (np.bincount(r["dev_y"]) + 1) / 79
    design = pooled_design(private)
    ys, case, cell = (design[k] for k in ("ys", "case", "cell"))
    mask, cid, strata = (design[k] for k in ("keep", "cid", "strata"))
    rows = {}
    anchors = fixed_references(r, prior, private)
    results = {}
    for tag in tags:
        record = json.loads((private / (tag + ".json")).read_text())
        rows[tag] = record
        if record["fold"] == -1:
            p = load(private / (tag + ".npz"))["test"]
            record["clinical"] = tr.score_metrics(y, p)
            record["loss"] = tr.estimate(tr.losses(y, p) / len(y), y, tr.COMPONENTS)
    reference_c = reference_m = None
    for method in FAMILIES:
        n = len(seeds(method))
        clinical_p: dict[str, list] = {k: [] for k in ARMS}
        simulated_p: dict[str, list] = {k: [] for k in ARMS}
        fold_rows = []
        betas = []
        for f in range(5):
            sf = slice(f * 2200, (f + 1) * 2200)
            for seed in seeds(method):
                tag = trial_id(f, method, seed)
                p = load(private / (tag + ".npz"))
                a = rows[tag]
                params = a["beta"], a["within"]
                betas.append(params)
                cp, mp = (transforms(p[ds], prior, *params) for ds in ("test", "sim"))
                a["arms"] = {}
                for k in ARMS:
                    clinical_p[k].append(cp[k])
                    simulated_p[k].append(mp[k])
                    a["arms"][k] = {
                        "clinical": tr.score_metrics(y, cp[k]),
                        "simulation": tr.score_metrics(ys[sf], mp[k]),
                    }
                zc, zm = tr.losses(y, cp["raw"]), tr.losses(ys[sf], mp["raw"])
                d, g = tr.contributions(
                    y,
                    zc,
                    ys[sf],
                    zm,
                    case[sf],
                    cell[100 * f : 100 * (f + 1)],
                    np.bincount(y) / len(y),
                )
                a["components"] = tr.estimate(d, g, tr.COLUMNS)
            cf = {k: aggregate(y, clinical_p[k][-n:]) for k in ARMS}
            mf = aggregate(ys[sf], simulated_p["raw"][-n:])
            d, g = tr.contributions(
                y,
                cf["raw"][:, :3],
                ys[sf],
                mf[:, :3],
                case[sf],
                cell[100 * f : 100 * (f + 1)],
                np.bincount(y) / len(y),
            )
            fold_rows.append(
                {
                    "fold": f,
                    "components": tr.estimate(d, g, tr.COLUMNS),
                    "W_gain": paired_stats(y, cf["raw"], cf["W"], 0.95),
                    "WP_gain": paired_stats(y, cf["WF"], cf["WP"], 0.95),
                }
            )
        cs = {k: aggregate(y, p) for k, p in clinical_p.items()}
        ms = {
            k: np.vstack(
                [aggregate(ys[:2200], p[f * n : (f + 1) * n]) for f in range(5)]
            )
            for k, p in simulated_p.items()
        }
        if method == "single-cnn":
            reference_c, reference_m = cs["raw"], ms["raw"]
        if reference_c is None or reference_m is None:
            raise ValueError("需先计算单拍参照")
        arms = {}
        for k in ARMS:
            c, m = cs[k], ms[k]
            arms[k] = {
                "clinical": summary_metrics(y, clinical_p[k]),
                "simulation": summary_metrics(ys[:2200], simulated_p[k]),
                "decomposition": tr.decomposition(
                    y, c[:, :3], ys, m[:, :3], case, cell, prior
                ),
                "vs_raw": change(y, cs["raw"], c),
                "sim_vs_raw": change(ys, ms["raw"], m, case, cell),
                "clinical_score": tr.estimate(c / len(y), y, VARIABLES),
                "clinical_ensemble": tr.score_metrics(
                    y, np.mean(clinical_p[k], axis=0)
                ),
            }
        res = arms["raw"]
        c, m = cs["raw"], ms["raw"]
        strict = tr.decomposition(
            y, c[:, :3], ys[mask], m[mask, :3], cid, strata, prior
        )
        ec = aggregate(
            y,
            [np.mean(clinical_p["raw"][i * n : (i + 1) * n], axis=0) for i in range(5)],
        )
        em = np.vstack(
            [
                individual(
                    ys[:2200], np.mean(simulated_p["raw"][i * n : (i + 1) * n], axis=0)
                )
                for i in range(5)
            ]
        )
        ensemble = tr.decomposition(y, ec[:, :3], ys, em[:, :3], case, cell, prior)
        d, g = tr.contributions(
            y, c[:, :3], ys, m[:, :3], case, cell, np.bincount(y) / len(y)
        )
        G, D = tr.interval(d[:, [9, 11]], g, 0.99375)
        stable = (
            G["lo"] > 0
            and D["lo"] > 0
            and all(v["components"]["dominance"]["estimate"] > 0 for v in fold_rows)
            and strict["clinical"]["dominance"]["estimate"] > 0
            and ensemble["clinical"]["dominance"]["estimate"] > 0
        )
        w = paired_stats(y, c, cs["W"], 0.975)
        wp = paired_stats(y, cs["WF"], cs["WP"], 0.975)
        interaction = cs["TP"] - cs["T"] - cs["P"] + c
        results[method] = {
            "arms": arms,
            "folds": fold_rows,
            "strict": strict,
            "seed_ensemble": ensemble,
            "primary": {
                "raw_gap": G,
                "dominance": D,
                "stable": stable,
                "W_gain": w,
                "WP_gain": wp,
                "W_stable": w["lo"] > 0
                and all(a["W_gain"]["estimate"] > 0 for a in fold_rows),
                "WP_stable": wp["lo"] > 0
                and all(a["WP_gain"]["estimate"] > 0 for a in fold_rows),
            },
            "clinical_vs_single": change(y, reference_c, c),
            "simulation_vs_single": change(ys, reference_m, m, case, cell),
            "excess_over_frequency": paired_stats(y, c, cs["WF"], 0.95),
            "more_than_half": paired_stats(y, c + cs["WF"], 2 * cs["W"], 0.95),
            "interaction": tr.estimate(interaction / len(y), y, VARIABLES),
            "beta_within": betas,
            "boundary_count": (
                (np.array(betas) <= 0.050001) | (np.array(betas) >= 2.999999)
            )
            .sum(0)
            .tolist(),
            "fit_count": len(betas),
        }
        print(
            "Summary complete", method, res["clinical"]["accuracy"]["mean"], flush=True
        )
    save(folder / "fits.json", rows)
    save(
        folder / "results.json",
        {"methods": results, "anchors": anchors, "strict_n": int(mask.sum())},
    )


def main(folder: Path, private: Path) -> None:
    """按锁定清单核对上轮输入，准备五份互斥留出，再启动有界拟合。"""
    torch.set_num_threads(1)
    previous = json.loads((ROOT / "rounds/01-partition/outputs.json").read_text())
    check_files({p: v for p, v in previous.items() if p.startswith(str(BASE) + "/")})
    bank = load_library(current_library(RUNS)[0])
    for i in range(5):
        data = fold_data(bank, i)
        save_arrays(private / f"bank{i}.npz", **data)
    del bank
    pooled_design(private)
    jobs = [
        (private, f, method, seed)
        for f in range(5)
        for method in FAMILIES
        for seed in seeds(method)
    ]
    jobs.extend(
        (private, -1, method, seed) for method in FAMILIES[1:] for seed in seeds(method)
    )
    require(len(jobs) == 57, "拟合计划数不符")
    with ProcessPoolExecutor(max_workers=3) as pool:
        tags = list(pool.map(fit_job, jobs))
    require(len(set(tags)) == 57, "拟合记录重复")
    summarize(private, folder, tags)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
