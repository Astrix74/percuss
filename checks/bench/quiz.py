"""固定生成十一道模拟题，或在临时目录用指定的两份资料核对公布的汇总。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from percuss.anatomy.sites import DETAILED, PATCH_SITE
from percuss.infer.bundle import calibrated, verify
from percuss.infer.folds import predict, split_cases, training_directory
from percuss.quiz.make import NAMES_11, SIMULATED, generate, item
from percuss.quiz.score import evaluate
from percuss.signal.prepare import paired_inputs
from percuss.simulate.library import BLOCK, assignments, block_path

ROOT = Path("runs/library-layerspeed-v4")


def examples() -> list:
    """取第零折首位留出者在各部位的第一拍，不添加噪声，也不按模型结果挑选。"""
    params = verify()
    cases = assignments(4500)
    train, exam = split_cases(
        np.array([c.heart for c in cases]), np.array([c.torso for c in cases]), 0
    )
    folder = training_directory(ROOT, 4500, True) / "fold-0"
    person = int(exam[0])
    start = person // BLOCK * BLOCK
    i = person - start
    with (
        np.load(folder / "exam.npz") as fold,
        np.load(block_path(ROOT, start, BLOCK)) as batch,
    ):
        np.testing.assert_array_equal(train, fold["training"])
        np.testing.assert_array_equal(exam, fold["exam"])
        labels = PATCH_SITE[fold["labels"][:40]]
        np.testing.assert_array_equal(labels, batch["site"][i])
        if (
            batch["heart"][i] != cases[person].heart
            or batch["torso"][i] != cases[person].torso
        ):
            raise ValueError("留出者的心脏或躯干与分组不一致。")
        picks = [np.flatnonzero(labels == s)[0] for s in DETAILED]
        waves = paired_inputs(batch["ectopic"][i : i + 1], batch["sinus"][i : i + 1])[
            picks
        ]
    probs = calibrated(predict(folder / "fold-0.safetensors", waves))
    rows = []
    for x, site, p in zip(waves, DETAILED, probs, strict=True):
        conditional = p[DETAILED] / p[DETAILED].sum()
        prediction = {
            "left": float(p[:6].sum() + p[13]),
            "sites": dict(zip(NAMES_11, conditional.tolist(), strict=True)),
        }
        rows.append(
            (x.tolist(), item(x, bool(site < 6), int(site), prediction, params))
        )
    return rows


def figures(result: dict) -> dict:
    """将需要核对的指标按公布时的小数位取整。"""
    left, sites = result["left"], result["sites"]
    actual = {}
    for k, label in (
        ("model", "回填答案"),
        ("network", "随包模型"),
        ("v2", "只看 V2"),
        ("right", "全部猜右"),
    ):
        row = left[k]
        actual[label + "答对"] = f"{row['correct']}/{result['n']}"
        actual[label + " AUC"] = round(row["auc"]["estimate"], 3)
        if k != "right":
            actual[label + "损失"] = round(row["loss"]["estimate"], 3)
        if k in ("model", "network"):
            actual[label + "八成把握"] = row["confident"]
            actual[label + "其中判错"] = row["wrong"]
            actual[label + "第一名"] = f"{sites[k]['first']}/{result['n_sites']}"
            actual[label + "名单覆盖"] = f"{sites[k]['covered']}/{result['n_sites']}"
            actual[label + "名单平均个数"] = round(sites[k]["size"]["estimate"], 2)
    actual["左右加人数第一名"] = f"{sites['counts']['first']}/{result['n_sites']}"
    return actual


def check(archive: Path, diagnosis: Path) -> bool:
    """将随包模型的回答原样回填再评分，退出临时目录后仅比较汇总。"""
    with TemporaryDirectory() as folder:
        out = Path(folder)
        generate(out, archive, diagnosis)
        key = out / "key.json"
        replies = out / "answers.jsonl"
        with replies.open("w", encoding="utf-8") as stream:
            for code, row in json.loads(key.read_text())["items"].items():
                stream.write(
                    json.dumps({"id": code, "reply": json.dumps(row["network"])}) + "\n"
                )
        result = evaluate(replies, key)
    expected = {
        "只看 V2答对": "215/234",
        "只看 V2 AUC": 0.904,
        "只看 V2损失": 0.257,
        "全部猜右答对": "182/234",
        "全部猜右 AUC": 0.5,
        "左右加人数第一名": "69/202",
    }
    for name in ("回填答案", "随包模型"):
        expected.update(
            {
                name + "答对": "215/234",
                name + " AUC": 0.951,
                name + "损失": 0.246,
                name + "八成把握": 177,
                name + "其中判错": 4,
                name + "第一名": "74/202",
                name + "名单覆盖": "173/202",
                name + "名单平均个数": 4.96,
            }
        )
    actual = figures(result)
    for label, value in actual.items():
        print(f"{label}为 {value}。")
    same = actual == expected and not any(result["unanswered"].values())
    print("与公布的成绩一致。" if same else "与公布的成绩不一致。")
    return same


def main() -> int:
    """没有明确指定真人资料时，只允许生成模拟题。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true", help="重建随包模拟题。")
    parser.add_argument("--archive", type=Path, help="指定原始压缩包。")
    parser.add_argument("--diagnosis", type=Path, help="指定原始诊断表。")
    args = parser.parse_args()
    if args.simulate and not args.archive and not args.diagnosis:
        SIMULATED.write_text(
            json.dumps(examples(), separators=(",", ":"), allow_nan=False) + "\n"
        )
        print("已生成 11 道模拟题。")
        return 0
    if not args.simulate and args.archive and args.diagnosis:
        try:
            return 0 if check(args.archive, args.diagnosis) else 1
        except (OSError, ValueError, ArithmeticError, RuntimeError, LookupError):
            print("核对未完成，请检查输入资料、随包模型和临时目录。")
            return 2
    parser.error("请单独使用 --simulate，或同时指定 --archive 和 --diagnosis。")


if __name__ == "__main__":
    raise SystemExit(main())
