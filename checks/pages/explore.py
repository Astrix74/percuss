"""生成互动页面的模拟起点、五种条件下的波形和预先计算的模型答案。

运行 uv run python -m checks explore 写入 viewer/explore.bin。
"""

import json
import struct
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from checks.pages.reference import TARGET
from percuss.anatomy.heart import Heart, alignment, load_heart
from percuss.anatomy.sites import DETAILED, NAMES, patches
from percuss.anatomy.torso import load_torso
from percuss.audit.worlds import arrival, changes, moved, raised
from percuss.infer.bundle import MODEL, verify
from percuss.infer.locate import locate, region
from percuss.metrics.classification import detailed, side
from percuss.physics.activation import Tissue
from percuss.physics.ecg import ecg
from percuss.physics.leadfield import Grid, cached_boundary
from percuss.signal.prepare import INDEPENDENT, prepare
from percuss.simulate.batch import origin_groups
from percuss.simulate.patient import Pose, position

OUTPUT = Path("viewer/explore.bin")
ATLAS = Path("runs/library-layerspeed-v4/train-4500-paired/atlas.npz")
WORLDS = ("base", "v25", "low", "upright", "slow")


def waveform(weights: np.ndarray, at: np.ndarray, slope: float) -> np.ndarray:
    """把动作电位上升到一半的时刻对齐到前沿抵达时刻。"""
    # ecg 在起搏前留出 30 ms，17 个采样点的上升段中点还要向后移 8 ms。
    return ecg(weights, at, slope)[INDEPENDENT, 30 + 8 :]


def select(heart: Heart, centers: np.ndarray) -> np.ndarray:
    """按分块顺序各取四个起点，先取中心，再使到已选点的最短距离最大。"""
    xyz = (heart.nodes - heart.marks[0]) @ alignment(heart, heart).T
    labels = patches(xyz, heart.site, centers)
    allowed = np.sort(np.concatenate(origin_groups(heart)))
    selected = []
    for i, center in enumerate(centers):
        group = allowed[labels[allowed] == i]
        if len(group) < 4:
            raise ValueError(f"第 {i + 1} 块不足四个可选起点。")
        points = xyz[group]
        index = np.linalg.norm(points - center, axis=1).argmin()
        distance = np.full(len(group), np.inf)
        for _ in range(4):
            selected.append(group[index])
            distance = np.minimum(
                distance, np.linalg.norm(points - points[index], axis=1)
            )
            index = distance.argmax()
    return np.asarray(selected)


def answer(raw: np.ndarray, sinus: np.ndarray) -> dict:
    """与单人报告共用预处理、定位和十一类名单，保留下结论前的概率。"""
    result = locate(MODEL, prepare(raw), prepare(sinus, "sinus"))
    scores = detailed(result.patches[None])[0]
    chosen = DETAILED[region(scores)]
    return {
        "left": result.left,
        "list": [NAMES[i] for i in chosen],
        "reason": result.abstain,
    }


def summarize(origins: list[dict], answers: list[dict]) -> dict:
    """左右按五成划分。名单长度、第一名和覆盖率共用十一类起点作分母。"""
    correct = errors = covered = first = length = total = 0
    for origin, prediction in zip(origins, answers, strict=True):
        p = prediction["left"]
        if (p >= 0.5) == origin["left"]:
            correct += 1
        elif max(p, 1 - p) >= 0.8:
            errors += 1
        if origin["scored"]:
            names = prediction["list"]
            total += 1
            first += origin["site"] == names[0]
            length += len(names)
            covered += origin["site"] in names
    return {
        "correct": correct,
        "errors": errors,
        "covered": covered,
        "total": total,
        "first": first,
        "mean": length / total,
    }


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    """取八条导联共有的时间段，再首尾相连计算相关系数。"""
    n = min(x.shape[1], y.shape[1])
    return float(np.corrcoef(x[:, :n].ravel(), y[:, :n].ravel())[0, 1])


def mistakes(origins: list[dict], answers: list[dict], key: str) -> dict:
    """分别计算两侧被判到对侧的起点数。"""
    missed = false = 0
    for origin, prediction in zip(origins, answers, strict=True):
        if origin["left"]:
            missed += prediction[key] < 0.5
        else:
            false += prediction[key] >= 0.5
    return {"missed": missed, "false": false}


def explain(origins: list[dict], waves: list[np.ndarray], worlds: list[dict]) -> dict:
    """用页面还原的波形选出四个示例，并统计典型条件下判错的原因。"""
    n = len(origins)
    base = worlds[0]["answers"]
    different = []
    similar = []
    wrong = []
    changed = []
    switched = 0
    nearest = np.full((n, n), -np.inf)
    for i, a in enumerate(origins):
        for j in range(i + 1, n):
            b = origins[j]
            distance = np.linalg.norm(np.subtract(a["origin"], b["origin"]))
            r = correlation(waves[i], waves[j])
            nearest[i, j] = nearest[j, i] = r
            if a["left"] != b["left"] and r <= 0:
                different.append((r, i, j))
            if (
                a["left"] == b["left"]
                and a["site"] != b["site"]
                and distance >= 20
                and r >= 0.95
            ):
                similar.append((-r, i, j))
        p = base[i]["left"]
        correct = (p >= 0.5) == a["left"]
        if not correct and max(p, 1 - p) >= 0.8:
            wrong.append((-max(p, 1 - p), i))
        flipped = False
        for w, world in enumerate(worlds[1:], start=1):
            result = world["answers"][i]
            p = result["left"]
            if correct and (p >= 0.5) != a["left"] and max(p, 1 - p) >= 0.8:
                flipped = True
            if a["scored"] and base[i]["list"][0] == a["site"] != result["list"][0]:
                changed.append((-correlation(waves[i], waves[w * n + i]), i, w))
        switched += flipped

    examples = []
    for cases in (different, similar):
        _, i, j = min(cases)
        examples.append({"source": i, "other": j, "world": 0, "count": len(cases)})
    _, i = min(wrong)
    sides = np.array([o["left"] for o in origins])
    j = int(np.where(sides != sides[i], nearest[i], -np.inf).argmax())
    examples.append({"source": i, "other": j, "world": 0, "count": len(wrong)})
    _, i, w = min(changed)
    examples.append(
        {
            "source": i,
            "other": None,
            "world": w,
            "count": len({k for _, k, _ in changed}),
        }
    )

    opposite = sides[nearest.argmax(axis=1)] != sides
    right = np.array([a["left"] >= 0.5 for a in base]) == sides
    return {
        "guides": examples,
        "switched": switched,
        "opposite": {
            "correct": int(sum(opposite & right)),
            "wrong": int(sum(opposite & ~right)),
        },
        "before": mistakes(origins, base, "rawLeft"),
        "after": mistakes(origins, base, "left"),
    }


def generate() -> bytes:
    """在同一平均心脏上只求两遍激动，逐条件重算权重、正常心跳和早搏。"""
    verify()
    with np.load(MODEL / "calibration.npz") as params:
        intercept, slope = float(params["intercept"]), float(params["slope"])
    heart = load_heart(Path("runs/hearts/average.npz"))
    torso = load_torso(Path("data"), 0)
    grid = Grid(cached_boundary(torso, Path("runs/fields/0.npz")))
    nodes = json.loads(TARGET.read_text())["nodes"]
    align = alignment(heart, heart)
    with np.load(ATLAS) as atlas:
        sources = select(heart, atlas["centers"])
    rotation, offset, _ = position(heart, torso, align, Pose())
    xyz = heart.nodes[sources] @ rotation.T + offset
    origins = [
        {
            "node": int(node),
            "origin": point.round(6).tolist(),
            "site": NAMES[label],
            "left": bool(left),
            "inner": bool(heart.coords.rho[node] < 0.5),
            "scored": bool(label in DETAILED),
        }
        for node, point, label, left in zip(
            sources, xyz, heart.site[sources], side(heart.site[sources]), strict=True
        )
    ]
    tissue = Tissue()
    times = []
    worlds = []
    waves = []
    encoded = []
    at = None
    for name in WORLDS:
        flags = changes(name, 0)
        if at is None or name == "slow":
            at = arrival(heart, tissue, sources, None, flags)
            times.append(np.rint(at[:-1, nodes]).astype("<u2"))
        rot, shift, _ = position(heart, torso, align, moved(Pose(), flags))
        electrodes = torso.electrodes
        if "v25" in flags:
            electrodes = raised(torso, electrodes, 25)
        field = grid.potential(electrodes, heart.fine @ rot.T + shift)
        weights = (heart.transfer.T @ field.T).T
        normal = ecg(weights, at[-1], tissue.slope)
        answers = []
        for activation in at[:-1]:
            wave = waveform(weights, activation, tissue.slope)[:, ::2].astype(float)
            step = float(np.max(np.abs(wave))) / 32767
            codes = np.rint(wave / step).astype("<i2")
            encoded.append(codes)
            waves.append(codes * step)
            prediction = answer(ecg(weights, activation, tissue.slope), normal)
            raw_left = float(expit((logit(prediction["left"]) - intercept) / slope))
            answers.append(
                {
                    **prediction,
                    "rawLeft": raw_left,
                    "samples": wave.shape[1],
                    "step": step,
                }
            )
        transform = rot @ rotation.T
        pose = np.column_stack((transform, shift - transform @ offset))
        worlds.append(
            {
                "name": name,
                "answers": answers,
                "pose": pose.round(9).ravel().tolist(),
                "summary": summarize(origins, answers),
                "timing": len(times) - 1,
            }
        )
        print(f"已完成 {name} 条件的 {len(answers)} 个起点。", flush=True)
    meta = {
        "origins": origins,
        "worlds": worlds,
        "threshold": float(expit(-intercept / slope)),
        **explain(origins, waves, worlds),
    }
    header = json.dumps(
        meta, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    header += b" " * (-len(header) % 4)
    return (
        struct.pack("<4sI", b"EXP2", len(header))
        + header
        + b"".join(a.tobytes() for a in times + encoded)
    )


def write_explore() -> None:
    """保存互动页使用的二进制数据。"""
    OUTPUT.write_bytes(generate())
