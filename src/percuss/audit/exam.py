"""逐折读取各世界的波形和真值，保存对照预测和最近邻结果。"""

from pathlib import Path
from time import monotonic

import numpy as np
from sklearn.linear_model import LogisticRegression

from percuss.audit.controls import TRAINING, weight_path
from percuss.audit.worlds import ANGLES, WORLDS, audit_root
from percuss.data.pilot import Pilot, read_pilot
from percuss.infer.folds import Fold, exam_inputs, pilot_inputs, predict
from percuss.metrics.classification import side
from percuss.run import save
from percuss.signal.prepare import fraction, paired_inputs, unit
from percuss.simulate.batch import collect
from percuss.simulate.library import current_library, load_library


def closest(query: np.ndarray, bank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逐批穷举本折训练心跳，内存中只保留一批相关和最像一次的编号。"""
    x = unit(query)
    values = np.empty(len(x), np.float32)
    indices = np.empty(len(x), np.int32)
    for start in range(0, len(x), 128):
        sl = slice(start, start + 128)
        corr = x[sl] @ bank.T
        best = corr.argmax(axis=1)
        indices[sl] = best
        values[sl] = corr[np.arange(len(best)), best]
    return values, indices


def wave_batch(root: Path, name: str, part: Fold) -> dict[str, np.ndarray]:
    """按存档顺序收集考试波形，命名世界只替换同一批起点的真值。"""
    base = collect(root / "base", part.exam)
    if name in ANGLES:
        with np.load(root / name / "labels.npz", allow_pickle=False) as z:
            sl = slice(100 * part.number, 100 * (part.number + 1))
            np.testing.assert_array_equal(z["source"][sl], base["source"])
            base["site"] = z["site"][sl]
    elif name != "base":
        base.update(collect(root / name, part.exam))
    return base


def test_inputs(root: Path, name: str, part: Fold, pilot: Pilot) -> np.ndarray:
    """模拟沿用该折考试噪声，试验组直接用分拍后的波形。"""
    if name == "pilot":
        return pilot_inputs(pilot, True)
    batch = wave_batch(root, name, part)
    return exam_inputs(
        paired_inputs(batch["ectopic"], batch["sinus"]), part.number, True
    )


def test_fold(data: Path, runs: Path, part: Fold) -> None:
    """分别保存各折单模型预测、左右对照和最近邻，无需留下高维网络激活。"""
    import torch

    torch.set_num_threads(1)
    root = audit_root(runs)
    pilot = read_pilot(data, runs)
    todo = [
        n
        for n in (*WORLDS, "pilot")
        if n not in ANGLES and not (root / n / f"fold-{part.number}.npz").exists()
    ]
    if not todo:
        return
    library = load_library(current_library(runs)[0])
    tr = part.training
    original = {
        "ectopic": library.ectopic[tr],
        "sinus": library.sinus[tr],
        "site": library.site[tr],
    }
    del library
    results = {name: {} for name in todo}
    start = monotonic()
    for name in todo:
        x = test_inputs(root, name, part, pilot)
        for k in TRAINING:
            a = x
            if k == "pvc":
                a = x.copy()
                a[:, 8:] = 0
            results[name][k] = predict(weight_path(root, part, k), a)
    # 一种身体的输入库不同。它的 V2 对照和最近邻也只从自己的训练数据中产生。
    for suffix in ("", "_body"):
        train = original if not suffix else collect(root / "one_body", tr)
        bank = unit(train["ectopic"])
        normal = unit(train["sinus"])
        truth = train["site"].ravel()
        raw = fraction(train["ectopic"].reshape(-1, 8, 40))
        lr = LogisticRegression(alpha=0.001, max_iter=1000).fit(
            raw[:, None], side(truth)
        )
        for name in todo:
            x = test_inputs(root, name, part, pilot)
            result = results[name]
            result["v2" + suffix] = lr.predict_proba(fraction(x)[:, None])[:, 1]
            best, idx = closest(x[:, :8], bank)
            result["near" + suffix] = best
            result["match" + suffix] = truth[idx]
            # 正常心跳每人一条，取第一次配对时的测量噪声。
            y = x if name == "pilot" else x[::40]
            result["sinus" + suffix] = closest(y[:, 8:], normal)[0]
            if suffix:
                save(root / name / f"fold-{part.number}.npz", **result)
            if monotonic() - start >= 48:
                print(
                    f"第 {part.number} 折已检索至 {name}，训练库为{'单一身体' if suffix else '多种身体'}。",
                    flush=True,
                )
                start = monotonic()
        del bank
    print(f"第 {part.number} 折全部世界已打分。", flush=True)
