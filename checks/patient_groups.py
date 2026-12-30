"""为“虚拟病人值多少真人”组好彩排卷和真人卷，运行后只保存汇总。"""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from checks.patient_value import (
    ARMS,
    SIDE_SIZES,
    SITE_SIZES,
    Arm,
    Group,
    measure,
    save,
)
from checks.published import check, rounded
from percuss.anatomy.sites import DETAILED, NAMES, PATCH_LEFT, PATCH_SITE
from percuss.bench.datasets import simulation
from percuss.infer.bundle import MODEL, verify
from percuss.infer.folds import folds, predict
from percuss.infer.network import BATCH, network
from percuss.metrics.classification import SITE_MATRIX, detailed
from percuss.metrics.formulas import rules
from percuss.study.records import Arrays, cohorts

PUBLISHED = Path("docs/research/patient-value.json")
RIGHT = DETAILED[DETAILED >= 6]
LEARNERS = [6, 18, 6, 7, 7, 7]
EXAMINEES = [20, 52, 18, 20, 24, 17]
YOSHIDA = 1.5
WAVE_NOISE, SCORE_NOISE = 2.8, 8.7


def log_scores(p: np.ndarray) -> np.ndarray:
    """在考题的几个选项内归一后取对数，再减去每人的平均值，极小概率先截到百万分之一。"""
    p = np.clip(p, 1e-6, None)
    logp = np.log(p / p.sum(1, keepdims=True))
    return logp - logp.mean(1, keepdims=True)


def right_scores(patches: np.ndarray) -> np.ndarray:
    """把分块概率加成右侧六个部位的分数。"""
    return log_scores((patches @ SITE_MATRIX)[:, RIGHT])


@torch.no_grad()
def embedding(models: list[torch.nn.Sequential], x: np.ndarray) -> np.ndarray:
    """接上五个网络倒数第二层的输出，每个网络 192 个数。"""
    batches = torch.as_tensor(x, dtype=torch.float32).split(BATCH)
    return np.concatenate(
        [torch.cat([m[:-1](b) for b in batches]).numpy() for m in models], axis=1
    ).astype(float)


def packaged() -> list[torch.nn.Sequential]:
    """核对校验值后载入随包的五个网络。"""
    verify()
    models = []
    for i in range(5):
        model = network()
        model.load_state_dict(load_file(str(MODEL / f"model-{i}.safetensors")))
        models.append(model.eval())
    return models


def untrained(group: int = 0) -> list[torch.nn.Sequential]:
    """同样结构、只有随机初值的五个网络，用来分开网络结构和虚拟病人的作用。group 选另一组初值。"""
    models = []
    for i in range(5):
        torch.manual_seed(20261230 + 100 * group + i)
        models.append(network().eval())
    return models


def formula(x: np.ndarray) -> np.ndarray:
    """Yoshida 比值离原文阈值多远，正值偏左。只取对数并截到正负三，不用本批真人调阈值。"""
    index = rules(x)[0]
    # V3 没有向上的波时比值趋于无穷，按最偏右处理。
    ratio = np.where(np.isfinite(index), index, np.inf)
    with np.errstate(divide="ignore"):
        value = np.clip(np.log(YOSHIDA) - np.log(ratio), -3, 3)
    return np.column_stack((value / 2, -value / 2))


def real_groups(archive: Path, diagnosis: Path) -> dict[str, Group]:
    """从公开原件组出右侧六部位和左右两道考题，先核对人数和已公布的首选命中数。"""
    torch.set_num_threads(1)
    parts = cohorts(archive, diagnosis)
    rows: Arrays = {}
    keep = [g["has_pvc"] & g["has_sinus"] for g in parts]
    for key in ("x", "site", "left"):
        rows[key] = np.concatenate(
            [g[key][m] for g, m in zip(parts, keep, strict=True)]
        )
    test = np.repeat([False, True], [int(m.sum()) for m in keep])
    if (int((~test).sum()), int(test.sum())) != (80, 234):
        raise ValueError("两种心跳齐全的人数与公布的不符")
    x, site = rows["x"], rows["site"]
    trained = packaged()
    patches = np.mean(
        [predict(MODEL / f"model-{i}.safetensors", x) for i in range(5)],
        axis=0,
        dtype=float,
    )
    known = test & np.isin(site, DETAILED)
    first = DETAILED[detailed(patches[known]).argmax(1)]
    if (int(known.sum()), int((first == site[known]).sum())) != (202, 44):
        raise ValueError("校准前的首选命中数没有重现公布的 44/202")
    features = {
        "wave": x.reshape(len(x), -1).astype(float),
        "trained": embedding(trained, x),
        "untrained": embedding(untrained(), x),
    }
    right = np.isin(site, RIGHT)
    y = np.searchsorted(RIGHT, site[right])
    for part, want in ((~test, LEARNERS), (test, EXAMINEES)):
        if np.bincount(y[part[right]], minlength=6).tolist() != want:
            raise ValueError("右侧部位人数与公布的不符")
    side = np.column_stack(
        (patches[:, PATCH_LEFT].sum(1), patches[:, ~PATCH_LEFT].sum(1))
    )
    return {
        "site": Group(
            y,
            test[right],
            {"virtual": right_scores(patches[right])},
            {k: v[right] for k, v in features.items()},
            np.flatnonzero(right),
        ),
        "side": Group(
            (~rows["left"]).astype(int),
            test,
            {"virtual": log_scores(side), "formula": formula(x)},
            features,
        ),
    }


def rehearsal_groups(runs: Path, seed: int) -> dict[str, Group]:
    """从五折留出的 500 位虚拟病人中配出与主考题相同的人数和部位，每人只用一拍。"""
    torch.set_num_threads(1)
    waves, scores, sites, people = [], [], [], []
    for part in folds(runs):
        data = simulation(runs, part.number)
        waves.append(data["x"])
        scores.append(right_scores(predict(part.weight, data["x"]).astype(float)))
        sites.append(PATCH_SITE[data["patch"]])
        people.append(1000 * part.number + data["group"])
    x, s, site, person = map(np.concatenate, (waves, scores, sites, people))
    rng = np.random.default_rng([20261230, seed])
    wanted = np.concatenate(
        [rng.permutation(np.repeat(np.arange(6), n)) for n in (LEARNERS, EXAMINEES)]
    )
    order = iter(rng.permutation(np.unique(person)))
    rows = []
    for k in wanted:
        for who in order:
            beats = np.flatnonzero((person == who) & (site == RIGHT[k]))
            if len(beats):
                rows.append(rng.choice(beats))
                break
        else:
            raise ValueError("虚拟病人不够，无法配齐部位")
    test = np.repeat([False, True], [sum(LEARNERS), sum(EXAMINEES)])
    feature = {"wave": x[rows].reshape(len(rows), -1).astype(float)}
    full = s[rows]
    # 加噪声后，两种信息单独使用时的好处与已知的真人情况相近。
    hazy = {"wave": feature["wave"] + rng.normal(0, WAVE_NOISE, feature["wave"].shape)}
    faint = {"virtual": full + rng.normal(0, SCORE_NOISE, full.shape)}
    return {
        "full": Group(wanted, test, {"virtual": full}, feature),
        "realistic": Group(wanted, test, faint, hazy),
    }


def rehearse(runs: Path, out: Path, jobs: int) -> dict:
    """只用虚拟病人检查程序，不读取任何真人文件。"""
    result = {
        name: measure(group, ARMS, SITE_SIZES, jobs)
        for name, group in rehearsal_groups(runs, 0).items()
    }
    save(out, result)
    return result


def value(archive: Path, diagnosis: Path, out: Path, jobs: int) -> bool:
    """重算真人成绩并与公布的汇总逐项比较，全部一致时返回真。"""
    groups = real_groups(archive, diagnosis)
    inner = {"trained": Arm(feature="trained"), "untrained": Arm(feature="untrained")}
    result = {
        "sites": [NAMES[i] for i in RIGHT],
        "site": measure(groups["site"], {**ARMS, **inner}, SITE_SIZES, jobs),
        "side": measure(
            groups["side"],
            {**ARMS, **inner, "formula": Arm(score="formula")},
            SIDE_SIZES,
            jobs,
        ),
    }
    computed = rounded(result)
    save(out, computed)
    return check("虚拟病人的价值", json.loads(PUBLISHED.read_text()), computed)
