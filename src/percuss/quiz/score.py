"""从模型原话中读取独立回答，按人配对比较左右和部位，只返回汇总。"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard

import numpy as np

from percuss.anatomy.sites import DETAILED
from percuss.metrics.bootstrap import Sample, interval, weights
from percuss.metrics.classification import side_and_counts
from percuss.study.scoring import binary, site_metrics

from . import QuizError
from .make import COUNTS, LEFT, NAMES_11


@dataclass
class Reply:
    """左右和部位可以只回答一项，主动放弃单独计数。"""

    left: float | None = None
    sites: np.ndarray | None = None
    declined: bool = False


def number(value: object) -> TypeGuard[int | float]:
    """排除 JSON 布尔值、负数和过大的数。"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 <= value <= 1.05
    )


def answer(obj: dict) -> Reply:
    """按十一类的固定顺序补零，只有总和在容差以内才归一。"""
    if obj.get("no_answer") is True:
        return Reply(declined=True)
    left = obj.get("left")
    result = Reply(float(left) if number(left) and left <= 1 else None)
    values = obj.get("sites")
    if isinstance(values, dict) and all(
        k in NAMES_11 and number(v) for k, v in values.items()
    ):
        total = math.fsum(values.values())
        if 0.95 <= total <= 1.05:
            result.sites = np.array([values.get(k, 0) for k in NAMES_11]) / total
    return result


def parse(text: str) -> Reply:
    """跳过周围的说明和代码围栏，只接受唯一一个有合格回答的对象。"""
    decoder = json.JSONDecoder()
    end = 0
    found = None
    while (start := text.find("{", end)) != -1:
        try:
            obj, end = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):
            end = start + 1
            continue
        reply = answer(obj)
        if reply.declined or reply.left is not None or reply.sites is not None:
            if found is not None:
                return Reply()
            found = reply
    return found or Reply()


def read_replies(path: Path, items: dict) -> dict[str, Reply]:
    """拒绝损坏、重复和不属于本卷的行，报错只指出行号和原因。"""
    result = {}
    with path.open("rb") as stream:
        for i, line in enumerate(stream, 1):
            try:
                row = json.loads(line.decode("utf-8"))
            except (ValueError, RecursionError):
                raise QuizError(f"答案文件第 {i} 行不是合法 JSON。") from None
            if (
                not isinstance(row, dict)
                or set(row) != {"id", "reply"}
                or not all(isinstance(v, str) for v in row.values())
            ):
                raise QuizError(f"答案文件第 {i} 行只能有 id 和 reply 两个文本字段。")
            code = row["id"]
            if code not in items:
                raise QuizError(f"答案文件第 {i} 行的编号不属于这套题。")
            if code in result:
                raise QuizError(f"答案文件第 {i} 行的编号重复。")
            result[code] = parse(row["reply"])
    return result


def side_table(
    y: np.ndarray, probs: dict[str, np.ndarray], ratio: np.ndarray, simulated: bool
) -> tuple[dict, dict]:
    """左右与 V2 共用终考的配对重抽、概率截断和原始占比排序。"""
    table = {}
    for name, p in probs.items():
        hit = (p >= 0.5) == y
        table[name] = {"correct": int(hit.sum())}
        if not simulated:
            sure = np.maximum(p, 1 - p) >= 0.8
            table[name].update(
                confident=int(sure.sum()), wrong=int((sure & ~hit).sum())
            )
    if simulated:
        return table, {}
    stats = binary(y, probs, {"v2": ratio}, "v2")
    for name, values in stats["methods"].items():
        table[name].update(values)
    return table, stats["differences"]["model_minus_v2"]


def site_table(y: np.ndarray, probs: dict[str, np.ndarray], simulated: bool) -> dict:
    """第一名并列时按部位表取在前者，名单与损失直接沿用终考规则。"""
    sample = Sample(
        np.ones((1, len(y))) if simulated else weights(len(y)), np.arange(len(y))
    )
    table = {}
    for name, p in probs.items():
        first = DETAILED[p.argmax(axis=1)] == y
        stats = site_metrics(sample, y, p)
        table[name] = {
            "first": int(first.sum()),
            "covered": round(float(stats["coverage"][0]) * len(y)),
        }
        if not simulated:
            table[name]["top1"] = interval(sample.mean(first))
            for metric in ("loss", "size", "coverage"):
                table[name][metric] = interval(stats[metric])
    return table


def evaluate(path: Path, key: Path) -> dict:
    """按评分依据的题号对齐答案，缺答时按未经加一的试验比例计分。"""
    meta = json.loads(key.read_text(encoding="utf-8"))
    with key.with_name("questions.jsonl").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != meta["sha256"]:
            raise QuizError("题目文件校验失败，请使用对应的 key.json。")
    items = meta["items"]
    simulated = meta["simulated"]
    if not isinstance(simulated, bool) or not items:
        raise QuizError("评分依据缺少题目或题目类型不符。")
    responses = read_replies(path, items)
    missing = len(items) - len(responses)
    skipped = sum(r.declined for r in responses.values())
    invalid_left = sum(r.left is None and not r.declined for r in responses.values())
    invalid_sites = sum(r.sites is None and not r.declined for r in responses.values())
    rows = list(items.values())
    replies = [responses.get(code, Reply()) for code in items]
    y = np.array([row["left"] for row in rows], dtype=bool)
    left = np.array([row["network"]["left"] for row in rows])
    predictions = {
        "model": np.array([LEFT if r.left is None else r.left for r in replies]),
        "right": np.zeros(len(y)),
        "v2": np.array([row["v2"] for row in rows]),
        "network": left,
    }
    side, diff = side_table(
        y, predictions, np.array([row["ratio"] for row in rows]), simulated
    )
    keep = np.array([row["site"] in NAMES_11 for row in rows])
    labels = np.array(
        [DETAILED[NAMES_11.index(rows[i]["site"])] for i in np.flatnonzero(keep)]
    )
    smooth = COUNTS + 1
    prior = np.broadcast_to(smooth / smooth.sum(), (len(labels), len(smooth)))
    probabilities = {
        "model": np.array(
            [COUNTS / COUNTS.sum() if r.sites is None else r.sites for r in replies]
        )[keep],
        "counts": side_and_counts(prior, left[keep]),
        "network": np.array(
            [[row["network"]["sites"][name] for name in NAMES_11] for row in rows]
        )[keep],
    }
    result = {
        "simulated": simulated,
        "n": len(rows),
        "n_sites": len(labels),
        "unanswered": {
            "missing": missing,
            "declined": skipped,
            "invalid_left": invalid_left,
            "invalid_sites": invalid_sites,
        },
        "left": side,
        "sites": site_table(labels, probabilities, simulated),
    }
    if simulated:
        result["note"] = "模拟题只检查格式，不与真人成绩合并。"
    else:
        result["difference"] = diff
    return result


def estimate(stat: dict) -> str:
    """把点估计和区间放在同一格。"""
    low, high = stat["ci95"]
    return f"{stat['estimate']:.3f} [{low:.3f}, {high:.3f}]"


def conclusion(name: str, stat: dict) -> str:
    """区间含零时不宣称有差别。"""
    low, high = stat["ci95"]
    return name + (
        "没有看出差别" if low <= 0 <= high else "较高" if low > 0 else "较低"
    )


def display(result: dict) -> str:
    """先交代缺答，再让每种办法出现在对应的同一张表里。"""
    n, m = result["n"], result["n_sites"]
    u = result["unanswered"]
    absent = u["missing"] + u["declined"]
    lines = [
        f"共 {n} 题，左右未作答 {absent + u['invalid_left']} 题，部位未作答 {absent + u['invalid_sites']} 题。",
        f"缺少 {u['missing']} 题，主动放弃 {u['declined']} 题。其余回复中，左右无效 {u['invalid_left']} 题，部位无效 {u['invalid_sites']} 题。未作答按试验组比例计分。",
    ]
    sim = result["simulated"]
    names = {
        "model": "被测模型",
        "right": "全部猜右",
        "network": "该折模型" if sim else "随包模型",
        "v2": "只看 V2",
        "counts": "左右加人数",
    }
    lines.append(
        result["note"] if sim else "方括号内为按人重抽 2000 次得到的 95% 区间。"
    )
    lines.append(
        "左右 | 答对" + ("" if sim else " | 把握至少八成 | 其中判错 | AUC | 对数损失")
    )
    for name, row in result["left"].items():
        line = f"{names[name]} | {row['correct']}/{n}"
        if not sim:
            line += f" | {row['confident']} | {row['wrong']} | {estimate(row['auc'])} | {estimate(row['loss'])}"
        lines.append(line)
    lines.append(
        "部位 | 第一名答对 | 八成名单覆盖"
        + ("" if sim else " | 名单平均个数 | 对数损失")
    )
    for name, row in result["sites"].items():
        line = f"{names[name]} | {row['first']}/{m} | {row['covered']}/{m}"
        if not sim:
            line += f" | {estimate(row['size'])} | {estimate(row['loss'])}"
        lines.append(line)
    if not sim:
        auc, loss = result["difference"]["auc"], result["difference"]["loss"]
        lines.append(
            f"被测模型减去只看 V2 的结果，AUC 差为 {estimate(auc)}，对数损失差为 {estimate(loss)}。"
        )
        lines.append(
            "与只看 V2 相比，被测模型的"
            + conclusion("AUC ", auc)
            + "，"
            + conclusion("对数损失", loss)
            + "。"
        )
    return "\n".join(lines)
