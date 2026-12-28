"""把模拟或真人心跳写成独立题目，对照概率与标签只进入本地评分文件。"""

import hashlib
import json
import secrets
from pathlib import Path

import numpy as np
from scipy.special import expit

from percuss.anatomy.sites import DETAILED, NAMES
from percuss.data.pilot import pilot_ids
from percuss.infer.locate import locate
from percuss.signal.prepare import INDEPENDENT, LEADS, Beat, fraction
from percuss.sources import SOURCES, matches
from percuss.study import records
from percuss.viewer import MODEL, sites, verify

from . import QuizError

NAMES_11 = tuple(NAMES[i] for i in DETAILED)
COUNTS = np.array([8, 2, 2, 4, 1, 6, 18, 6, 7, 7, 7])
LEFT = 17 / 80
SIMULATED = Path(__file__).with_name("simulated.json")
LEAD_NAMES = [LEADS[i] for i in INDEPENDENT]


def prompt(waves: np.ndarray, simulated: bool) -> str:
    """同时给出两拍的全部采样点和固定背景，不向模型传入标签或编号。"""
    population = (
        "这是一道模拟题，模拟心室流出道早搏。"
        if simulated
        else "这道真人题来自同一家医院的心室流出道早搏患者。"
    )
    counts = "、".join(
        f"{name} {n} 人" for name, n in zip(NAMES_11, COUNTS, strict=True)
    )
    lines = [
        population
        + "请根据同一个人的早搏和正常心跳，估计早搏起点在左侧的概率，并假定起点属于下列 11 个部位之一，估计各部位的概率。",
        "左侧包括 LCC（主动脉瓣左冠窦）、RCC（主动脉瓣右冠窦）、LCC-RCC（左右冠窦交界）、AMC（主动脉瓣与二尖瓣连接处）、Summit（左室顶部）。",
        "右侧包括 AC（肺动脉瓣前窦）、LC（肺动脉瓣左窦）、RC（肺动脉瓣右窦）、AnteriorSeptal（右室流出道前间隔）、PosteriorSeptal（右室流出道后间隔）、FreeWall（右室流出道游离壁）。",
        f"试验组 80 人中，左侧 17 人、右侧 63 人。属于上述部位的 68 人中，{counts}。这些比例仅供参考，不能作为本题答案。",
        "导联依次为"
        + "、".join(LEAD_NAMES)
        + "。每行从早到晚有 40 点，间隔 5 ms。每次心跳分别除以该拍八个导联所有点的均方根，无法比较绝对电压。",
    ]
    for label, beat in zip(("早搏", "正常心跳"), (waves[:8], waves[8:]), strict=True):
        lines.append(label)
        for lead, row in zip(LEAD_NAMES, beat, strict=True):
            lines.append(lead + " " + " ".join(f"{v:.2f}" for v in row))
    lines.append(
        '请只返回一个 JSON 对象。left 填 0 到 1 的左侧概率。sites 填以部位英文代号为键、非负概率为值的对象，总和为 1，省略的部位计 0。无法作答时返回 {"no_answer":true}。'
    )
    return "\n".join(lines)


def network(waves: np.ndarray) -> dict:
    """复用单人报告的五模型平均、左右校准和十一类条件概率。"""
    answer = locate(MODEL, Beat(waves[:8], "ectopic"), Beat(waves[8:], "sinus"))
    rows, _ = sites(answer)
    return {
        "left": answer.left,
        "sites": {
            row["name"]: row["conditional"]
            for row in rows
            if row["conditional"] is not None
        },
    }


def item(
    waves: np.ndarray, left: bool, site: int, prediction: dict, params: dict
) -> dict:
    """保留 V2 原始占比用于排序，拟合后的概率用于判断和损失。"""
    ratio = float(fraction(waves[None, :8].astype(float))[0])
    return {
        "left": left,
        "site": NAMES[site] if site in DETAILED else None,
        "network": prediction,
        "ratio": ratio,
        "v2": float(expit(params["intercept"] + params["slope"] * ratio)),
    }


def clinical(archive: Path, diagnosis: Path) -> list[tuple[np.ndarray, dict]]:
    """先核对两个文件，再在内存里排除试验组和心跳不全者。"""
    for path, name in ((archive, records.WAVES), (diagnosis, records.DIAGNOSIS)):
        if not matches(path, SOURCES["otva"][name]["md5"]):
            raise QuizError(f"{name} 缺失或校验失败，请提供原始文件。")
    params = verify()
    data = records.extract(archive, np.asarray(pilot_ids()), False)
    truth = records.diagnoses(diagnosis, data["ids"])
    selected = []
    for i in np.flatnonzero(data["has_pvc"] & data["has_sinus"]):
        x = data["x"][i]
        key = item(x, bool(truth["left"][i]), int(truth["site"][i]), network(x), params)
        selected.append((x, key))
    return selected


def generate(
    out: Path, archive: Path | None = None, diagnosis: Path | None = None
) -> int:
    """先脱离来源顺序，再固定种子打乱，每次独立生成题号后缀以识别混用的答卷。"""
    questions = out / "questions.jsonl"
    key = out / "key.json"
    if questions.exists() or key.exists():
        raise QuizError("目录已有题目或评分依据，请另选目录。")
    if archive is None and diagnosis is None:
        rows = [
            (np.array(x, dtype=np.float32), answer)
            for x, answer in json.loads(SIMULATED.read_text())
        ]
    elif archive is not None and diagnosis is not None:
        rows = clinical(archive, diagnosis)
    else:
        raise QuizError("真人题需要同时提供 --archive 和 --diagnosis。")
    rows.sort(key=lambda pair: hashlib.sha256(pair[0].tobytes()).digest())
    np.random.default_rng(20261229).shuffle(rows)
    items = {}
    lines = []
    for n, (x, answer) in enumerate(rows, 1):
        code = f"{n:03}-{secrets.token_hex(4)}"
        lines.append(
            json.dumps(
                {"id": code, "prompt": prompt(x, archive is None)}, ensure_ascii=False
            )
            + "\n"
        )
        items[code] = answer
    content = "".join(lines).encode()
    metadata = {
        "simulated": archive is None,
        "sha256": hashlib.sha256(content).hexdigest(),
        "items": items,
    }
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with questions.open("xb") as stream:
        stream.write(content)
    with key.open("x", encoding="utf-8") as target:
        json.dump(metadata, target, allow_nan=False)
    return len(rows)
