"""生成互动页面的模拟起点、五种条件下的波形和预先计算的模型答案。"""

import json
import struct
from pathlib import Path

import numpy as np

from checks.reference import TARGET, waveform
from percuss.anatomy.heart import Heart, alignment, load_heart
from percuss.anatomy.sites import DETAILED, NAMES, patches
from percuss.anatomy.torso import load_torso
from percuss.audit.worlds import arrival, changes, moved, raised
from percuss.infer.locate import locate
from percuss.metrics.classification import side
from percuss.physics.activation import Tissue
from percuss.physics.ecg import ecg
from percuss.physics.leadfield import Grid, cached_boundary
from percuss.signal.prepare import prepare
from percuss.simulate.batch import origin_groups
from percuss.simulate.patient import Pose, position
from percuss.viewer import MODEL, sites, verify

OUTPUT = Path("viewer/explore.bin")
ATLAS = Path("runs/library-layerspeed-v4/train-4500-paired/atlas.npz")
WORLDS = ("base", "v25", "low", "upright", "slow")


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
    rows, _ = sites(result)
    chosen = sorted(
        (r for r in rows if r["candidate"]), key=lambda r: -r["conditional"]
    )
    return {
        "left": result.left,
        "list": [r["name"] for r in chosen],
        "reason": result.abstain,
    }


def summarize(origins: list[dict], answers: list[dict]) -> dict:
    """左右按五成划分，另统计有八成把握却判错的起点和十一类名单覆盖数。"""
    correct = errors = covered = total = 0
    for origin, prediction in zip(origins, answers, strict=True):
        p = prediction["left"]
        if (p >= 0.5) == origin["left"]:
            correct += 1
        elif max(p, 1 - p) >= 0.8:
            errors += 1
        if origin["scored"]:
            total += 1
            covered += origin["site"] in prediction["list"]
    return {"correct": correct, "errors": errors, "covered": covered, "total": total}


def guides(
    origins: list[dict], waves: list[np.ndarray], worlds: list[dict]
) -> list[dict]:
    """按事先写入规格的标准统计全部符合条件的点对和起点，再取极端例子。"""
    different = []
    similar = []
    wrong = []
    missed = []
    for i, a in enumerate(origins):
        for j in range(i + 1, len(origins)):
            b = origins[j]
            distance = np.linalg.norm(np.subtract(a["origin"], b["origin"]))
            n = min(waves[i].shape[1], waves[j].shape[1])
            x, y = (waves[k][:, :n].ravel() for k in (i, j))
            r = float(np.corrcoef(x, y)[0, 1])
            if a["left"] != b["left"] and r <= 0:
                different.append((r, i, j))
            if (
                a["left"] == b["left"]
                and a["site"] != b["site"]
                and distance >= 20
                and r >= 0.95
            ):
                similar.append((-r, i, j))
        if (worlds[0]["answers"][i]["left"] >= 0.5) != a["left"]:
            continue
        for w, world in enumerate(worlds[1:], start=1):
            result = world["answers"][i]
            p = result["left"]
            confidence = max(p, 1 - p)
            if (p >= 0.5) != a["left"]:
                if confidence >= 0.8:
                    wrong.append((-confidence, i, w))
            elif a["scored"] and a["site"] not in result["list"]:
                included = a["site"] in worlds[0]["answers"][i]["list"]
                missed.append((not included, -confidence, i, w))
    examples = []
    for cases in (different, similar):
        _, i, j = min(cases)
        examples.append({"source": i, "other": j, "world": 0, "count": len(cases)})
    if wrong:
        _, i, w = min(wrong)
        count = len({k for _, k, _ in wrong})
    else:
        _, _, i, w = min(missed)
        count = len({k for _, _, k, _ in missed})
    examples.append(
        {
            "source": i,
            "other": None,
            "world": w,
            "count": count,
            "fallback": not wrong,
        }
    )
    return examples


def generate() -> bytes:
    """在同一平均心脏上只求两遍激动，逐条件重算权重、正常心跳和早搏。"""
    verify()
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
            wave = waveform(weights, activation, tissue.slope)[:, ::2].astype("<f4")
            prediction = answer(ecg(weights, activation, tissue.slope), normal)
            answers.append({**prediction, "samples": wave.shape[1]})
            waves.append(wave)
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
        "guides": guides(origins, waves, worlds),
    }
    header = json.dumps(
        meta, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    header += b" " * (-len(header) % 4)
    return (
        struct.pack("<4sI", b"EXP1", len(header))
        + header
        + b"".join(a.tobytes() for a in times + waves)
    )


if __name__ == "__main__":
    OUTPUT.write_bytes(generate())
