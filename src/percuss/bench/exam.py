"""按折组织训练和盲测。原始考试存档只读，新增概率逐个世界保存。"""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from percuss.audit.exam import test_inputs
from percuss.audit.signals import seed_files
from percuss.audit.worlds import ANGLES, WORLDS, audit_root
from percuss.bench import Locator, validate
from percuss.bench.frozen import store_model
from percuss.bench.models import ROUNDS, Network, Trees, trainable
from percuss.data.pilot import Pilot, pilot_ids, read_pilot
from percuss.infer.folds import Fold, exam_inputs, predict
from percuss.metrics.classification import nll
from percuss.run import save, write_json
from percuss.signal.prepare import paired_inputs
from percuss.simulate.library import assignments, current_library, load_library

EXAMS = (*WORLDS, "pilot")


class Saved:
    """复用原五折模型和报警实验的额外种子。"""

    def __init__(self, name: str, runs: Path, part: Fold):
        """为当前折选取单模型或五个种子的权重路径。"""
        self.name = name
        self.paths = [part.weight]
        if name == "ensemble":
            self.paths.extend(seed_files(runs, part.number).values())

    def fit(self, x: np.ndarray, patch: np.ndarray, fold: int) -> None:
        """沿用已保存的权重，跳过本折训练。"""

    def predict(self, x: np.ndarray) -> np.ndarray:
        """用本折已训练的模型计算分块概率。"""
        return cnn_probabilities(self.paths, x)


def cnn_probabilities(paths: list[Path], x: np.ndarray) -> np.ndarray:
    """单模型保留原始概率，多种子按分块等权平均。"""
    preds = [predict(path, x) for path in paths]
    return preds[0] if len(preds) == 1 else np.mean(preds, axis=0)


def pilot_data(data: Path, runs: Path) -> Pilot:
    """只复用已分拍的试验组，防止在考试时更新波形。"""
    try:
        for i, key in enumerate(pilot_ids()):
            cache = runs / "beats" / f"{i:02}.npz"
            csv = data / "otva" / "pilot" / f"{key}.csv"
            if not cache.exists() or cache.stat().st_mtime_ns < csv.stat().st_mtime_ns:
                raise ValueError("试验组分拍缓存缺失或已过期")
        pilot = read_pilot(data, runs)
    except OSError:
        raise ValueError("试验组原件或分拍缓存不完整") from None
    if len(pilot.ids) != 80:
        raise ValueError("试验组应有 80 人")
    return pilot


def training(
    runs: Path, part: Fold, people: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """只向模型交付选中病人的心跳和本折分块。"""
    if not np.isin(people, part.training).all():
        raise ValueError("训练名单超出本折训练病人")
    with np.load(part.folder / "atlas.npz", allow_pickle=False) as atlas:
        np.testing.assert_array_equal(atlas["train"], part.training)
        np.testing.assert_array_equal(atlas["centers"], part.centers)
        patch = atlas["labels"][people].ravel()
    library = load_library(current_library(runs)[0])
    return paired_inputs(library.ectopic[people], library.sinus[people]), patch


def inner_split(parts: list[Fold]) -> tuple[np.ndarray, np.ndarray]:
    """第 0 折内部另留第 1 组解剖。所有折实际考试的 500 人都不参加选参。"""
    cases = assignments(4500)
    people = np.setdiff1d(parts[0].training, np.concatenate([p.exam for p in parts]))
    heart = np.array([c.heart for c in cases])
    torso = np.array([c.torso for c in cases])
    h = np.isin(heart[people], heart[parts[1].exam])
    t = np.isin(torso[people], torso[parts[1].exam])
    return people[~h & ~t], people[h & t]


def select(runs: Path, parts: list[Fold], name: str) -> dict:
    """比较同一训练过程的两个轮次，只有内层验证集参与选择。"""
    dest = runs / "bench" / name / "selection.json"
    if dest.exists():
        return json.loads(dest.read_text())
    train, valid = inner_split(parts)
    x, y = training(runs, parts[0], train)
    vx, vy = training(runs, parts[0], valid)
    vx = exam_inputs(vx, 0, True)
    candidates = ROUNDS[name]
    model = trainable(name, max(candidates))
    start = perf_counter()
    trials = []
    for step in model.stages(x, y, 0):
        if step in candidates:
            loss = nll(validate(model.predict(vx), len(vy)), vy)
            trials.append({"rounds": step, "loss": loss})
    info = {
        "training": len(train),
        "validation": len(valid),
        "trials": trials,
        "rounds": min(trials, key=lambda t: t["loss"])["rounds"],
        "seconds": perf_counter() - start,
    }
    write_json(dest, info)
    return info


def verify(root: Path, world: str, fold: int, p: np.ndarray) -> None:
    """命名世界共用零改动的预测，只有答案不同。"""
    source = "base" if world in ANGLES else world
    with np.load(root / source / f"fold-{fold}.npz", allow_pickle=False) as z:
        ref = z["x2"]
    if p.shape != ref.shape or p.dtype != ref.dtype or p.tobytes() != ref.tobytes():
        raise ValueError(f"cnn 第 {fold} 折 {world} 概率与错误分析存档不符，停止考试")


def external_prediction(
    model: Locator, rows: np.ndarray, fold: int, world: str
) -> np.ndarray:
    """模拟器按部位连续取点。只给外接模型乱序波形，再还原每一拍的答案。"""
    order = np.random.default_rng([20261229, fold, EXAMS.index(world)]).permutation(
        len(rows)
    )
    predicted = validate(model.predict(rows[order]), len(rows))
    restored = np.empty_like(predicted)
    restored[order] = predicted
    return restored


def examine(
    data: Path, runs: Path, part: Fold, model: Locator, *, external: bool = False
) -> None:
    """通过检查后才保存概率。命名世界复用同一输入的预测。"""
    root = audit_root(runs)
    fold = part.number
    dest = runs / "bench" / model.name / f"fold-{fold}"
    remaining = [w for w in EXAMS if not (dest / f"{w}.npz").exists()]
    if not remaining:
        return
    pilot = pilot_data(data, runs)
    if any(w not in ANGLES for w in remaining) and not isinstance(model, Saved):
        x, patch = training(runs, part, part.training)
        start = perf_counter()
        model.fit(x, patch, fold)
        write_json(dest / "fit.json", {"seconds": perf_counter() - start})
        if isinstance(model, (Network, Trees)):
            store_model(dest, model)
        del x, patch
    for world in remaining:
        if world in ANGLES:
            with np.load(dest / "base.npz", allow_pickle=False) as z:
                prob = z["probability"]
        else:
            rows = test_inputs(root, world, part, pilot)
            prob = (
                external_prediction(model, rows, fold, world)
                if external
                else model.predict(rows)
            )
        try:
            p = validate(prob, 80 if world == "pilot" else 40 * len(part.exam))
        except ValueError as error:
            raise ValueError(f"{model.name} 第 {fold} 折 {world}，{error}") from error
        if model.name == "cnn":
            verify(root, world, fold, p)
        save(dest / f"{world}.npz", probability=p)
    print(f"{model.name} 第 {fold} 折已保存 {len(remaining)} 组预测。", flush=True)
