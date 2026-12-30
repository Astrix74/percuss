"""按预先写定的探索方案重训外部方法，经 Bench v2 交卷，仅保留汇总。"""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
import sklearn

from checks.published import compare
from checks.site_models import UPSTREAM, K, train
from percuss.anatomy.sites import DETAILED
from percuss.bench.baselines import baseline, clinical
from percuss.bench.datasets import export
from percuss.bench.exchange import (
    create,
    encode,
    evaluate,
    read_inputs,
    read_key,
    submission,
)
from percuss.bench.tasks import CLASSES, PROTOCOL
from percuss.infer.folds import folds, split_cases
from percuss.metrics.classification import side_and_counts
from percuss.simulate.library import assignments, current_library, load_library
from percuss.study.records import cohorts

RESEARCH = Path(__file__).resolve().parents[1] / "docs/research"
PLAN = "def04cf474bf5c0e189162650c2fde826e08c529a3f1eb5603a4e47cd10cc8c6"
LABELS = CLASSES["site11"]
METHODS = ("zheng", "upf", "vae")


def training_cases() -> np.ndarray:
    """第零折训练区内只用首轮实测 CT 与非平均躯干的交叉组合。"""
    cases = assignments(4500)
    hearts = np.array([c.heart for c in cases])
    torsos = np.array([c.torso for c in cases])
    train_idx, test_idx = split_cases(hearts, torsos, 0)
    idx = train_idx[(train_idx < 520) & (torsos[train_idx] != 0)]
    if (
        len(idx) != 320
        or len(set(hearts[idx])) != 16
        or len(set(torsos[idx])) != 20
        or set(hearts[idx]) & set(hearts[test_idx])
        or set(torsos[idx]) & set(torsos[test_idx])
    ):
        raise ValueError("训练与留出解剖分组不符")
    return idx


def simulate(runs: Path) -> tuple[np.ndarray, np.ndarray]:
    """只向分类器提供每个命名部位的两拍早搏。"""
    idx = training_cases()
    part = folds(runs)[0]
    bank = load_library(current_library(runs)[0])
    columns = (2 * DETAILED[:, None] + np.arange(2)).ravel()
    sites = bank.site[idx][:, columns]
    if (
        not np.isin(idx, part.training).all()
        or not (sites == np.repeat(DETAILED, 2)).all()
    ):
        raise ValueError("模拟标签或分组不符")
    return bank.ectopic[idx][:, columns].reshape(-1, 8, 40), np.searchsorted(
        DETAILED, sites.ravel()
    )


def development(archive: Path, diagnosis: Path) -> tuple[np.ndarray, np.ndarray]:
    """从已核对的原件按固定名单切出训练病例。禁止读取检验组标签来拟合。"""
    pilot, exam = cohorts(archive, diagnosis)
    use = pilot["has_pvc"] & pilot["has_sinus"] & np.isin(pilot["site"], DETAILED)
    if (
        len(pilot["ids"]) != 84
        or len(exam["ids"]) != 250
        or use.sum() != 68
        or set(pilot["ids"]) & set(exam["ids"])
    ):
        raise ValueError("开发组和检验组重叠或计数不符")
    return pilot["x"][use, :8], np.searchsorted(DETAILED, pilot["site"][use])


def diagnostics(y: np.ndarray, p: np.ndarray) -> dict:
    """描述少数类和给定真实侧别时的部位能力。仅评分后使用真侧。"""
    left = DETAILED < 6
    same = left[y, None] == left[None, :]
    mass = (p * same).sum(1)
    first = p.argmax(1)
    support = np.bincount(y, minlength=K)
    hits = np.bincount(y[first == y], minlength=K)
    observed = support > 0
    within = np.where(same, p, -1).argmax(1)
    true = p[np.arange(len(y)), y]
    loss = -np.log(true.clip(1e-15) / (p.clip(1e-15) * same).sum(1))
    return {
        "macro_recall": float(np.mean(hits[observed] / support[observed])),
        "zero_hits": int((observed & (hits == 0)).sum()),
        "zero_true": int((true == 0).sum()),
        "known_side_correct": int(((within == y) & (mass > 0)).sum()),
        "known_side_loss": float(loss.mean()),
        "missing_side": int((mass == 0).sum()),
        "first_choices": dict(
            zip(LABELS, np.bincount(first, minlength=K).tolist(), strict=True)
        ),
    }


def write_answer(
    out: Path, digest: str, ids: list[str], name: str, track: str, p: np.ndarray
) -> None:
    """按公开协议写完整概率，和内置对照使用相同的严格读回校验。"""
    manifest = {
        "protocol": PROTOCOL,
        "task": "site11",
        "input_sha256": digest,
        "model": name,
        "training": track,
        "clinical_use": ["fit"] if track == "real" else [],
        "kind": "probability",
        "version": "1",
    }
    rows = (
        encode({"id": i, "prediction": dict(zip(LABELS, row, strict=True))})
        for i, row in zip(ids, p.tolist(), strict=True)
    )
    create(out, encode(manifest) + b"".join(rows))


def submit_models(
    dest: Path,
    booklets: dict[str, Path],
    x: np.ndarray,
    y: np.ndarray,
    track: str,
    source: Path,
) -> None:
    """相同权重答不同卷，预测时只读 inputs.jsonl。"""
    tests = {label: read_inputs(file) for label, file in booklets.items()}
    for method in (
        ("single-cnn", *METHODS)
        if track == "simulation"
        else ("frequency", "v2-frequency", *METHODS)
    ):
        print(f"训练 {track} / {method}，{len(y)} 拍。", flush=True)
        predict = (
            train(method, x, y, source)
            if method not in ("frequency", "v2-frequency")
            else None
        )
        for label, (meta, digest, ids, waves) in tests.items():
            if meta["task"] != "site11" or meta["dataset"] != label:
                raise ValueError("试卷任务不符")
            if predict is not None:
                p = predict(waves[:, :8])
            else:
                prior = (np.bincount(y, minlength=K) + 1) / (len(y) + K)
                p = np.tile(prior, (len(ids), 1))
                if method == "v2-frequency":
                    p = side_and_counts(p, clinical("v2", "side", waves)[:, 0])
            name = f"{track}-{method}"
            write_answer(dest / label / (name + ".jsonl"), digest, ids, name, track, p)


def score(path: Path, key_file: Path) -> dict:
    """沿用正式分数，并在汇总中增加预定的诊断，不写逐人结果。"""
    key = read_key(key_file)
    y = np.array([LABELS.index(v["label"]) for v in key["answers"].values()])
    summaries = {}
    for file in sorted(path.glob("*.jsonl")):
        header, p = submission(file, key)
        name = header["model"]
        against = None
        if name in [f"simulation-{m}" for m in METHODS]:
            against = path / "simulation-single-cnn.jsonl"
        if name in [f"real-{m}" for m in METHODS]:
            against = path / "real-frequency.jsonl"
        result = evaluate(key_file, file, against)
        if result["metrics"]["answered"] != len(y) or name in summaries:
            raise ValueError("缺题或方法重复")
        summaries[name] = {
            "metrics": result["metrics"],
            "diagnostics": diagnostics(y, p),
            "training": header["training"],
            "clinical_use": header["clinical_use"],
        }
        if against:
            summaries[name]["against"] = against.stem
            summaries[name]["difference"] = result["difference"]
    return summaries


def run(archive: Path, diagnosis: Path, runs: Path, source: Path) -> dict:
    """临时目录保存试卷和答卷。原件、模型和研究记录始终只读。"""
    import torch

    torch.set_num_threads(1)
    if (
        hashlib.sha256((RESEARCH / "external-sites-plan.md").read_bytes()).hexdigest()
        != PLAN
    ):
        raise ValueError("方案校验失败")
    if hashlib.sha256(source.read_bytes()).hexdigest() != UPSTREAM:
        raise ValueError("作者网络校验失败")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        dest = root / "answers"
        print("从公开原件生成统一的 11 类真人卷和第零折模拟卷。", flush=True)
        count = export(
            root / "otva", "site11", "otva", archive=archive, diagnosis=diagnosis
        )
        n = export(root / "simulation", "site11", "simulation", runs=runs, fold=0)
        if count != 202 or n != 2200:
            raise ValueError("题量与方案不符")
        books = {
            label: root / label / "inputs.jsonl" for label in ("simulation", "otva")
        }
        x, y = simulate(runs)
        submit_models(dest, books, x, y, "simulation", source)
        print("按固定开发组名单读取训练数据。", flush=True)
        a, b = development(archive, diagnosis)
        submit_models(dest, {"otva": books["otva"]}, a, b, "real", source)
        for name in ("cnn", "cnn-calibrated"):
            baseline(books["otva"], dest / "otva" / (name + ".jsonl"), name)
        scores = {
            label: score(dest / label, root / label / "private/key.json")
            for label in books
        }
        old = json.loads((RESEARCH / "bench-v2.json").read_text())
        for name in ("cnn", "cnn-calibrated"):
            _, wrong = compare(
                old["scores"]["site11"][name],
                scores["otva"][name]["metrics"],
                tolerance=1e-6,
            )
            if wrong:
                raise ValueError(f"原网络成绩不符 {wrong[0]}")
        return {
            "plan": PLAN,
            "protocol": PROTOCOL,
            "vae_sha256": UPSTREAM,
            "versions": {
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "sklearn": sklearn.__version__,
            },
            "training_counts": {
                k: dict(zip(LABELS, np.bincount(v).tolist(), strict=True))
                for k, v in (("real", b), ("simulation", y))
            },
            "scores": scores,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--diagnosis", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument(
        "--vae", type=Path, required=True, help="固定版本的作者网络文件"
    )
    parser.add_argument("--out", type=Path, help="新建汇总文件。省略时与已记录结果比较")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("请指定新的输出文件")
    result = run(args.archive, args.diagnosis, args.runs, args.vae)
    if args.out:
        create(
            args.out, (json.dumps(result, allow_nan=False, indent=2) + "\n").encode()
        )
        print("已保存汇总。")
    else:
        ref = json.loads((RESEARCH / "external-sites.json").read_text())
        total, errors = compare(ref, result, tolerance=1e-6)
        if errors:
            raise SystemExit(f"共 {total} 项，{len(errors)} 项不一致，首项 {errors[0]}")
        print(f"共 {total} 项与记录一致。")
