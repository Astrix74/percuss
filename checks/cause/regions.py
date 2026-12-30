"""改变快速层后，起搏时长、束支阻滞和人群波形能否同时符合测量？checks cause --part regions 的结果存入 runs/cause/recomputed/regions/。"""

import numpy as np

from checks.cause.cases import Case, Paths
from checks.cause.rules import RULES, Propagation
from checks.simulation.physics import assess, pacing_directions, pacing_records
from percuss.anatomy.heart import Heart, alignment
from percuss.anatomy.torso import load_torso
from percuss.physics.activation import earliest
from percuss.run import save, write_json
from percuss.signal.prepare import INDEPENDENT
from percuss.simulate.patient import draw, patient


def people(paths: Paths, number: int) -> None:
    """同一个人只计算一次电极权重，七种规则使用同样的早搏和正常激动起点。"""
    dest = paths.root / f"regions/people-{number}.npz"
    if dest.exists():
        return
    case = Case.draw(paths, number)
    field = case.weights(
        paths.grid(case.torso, number // 3), case.pose, case.electrodes
    )
    beats = []
    for rule in RULES:
        graph = Propagation(case.heart, case.tissue, rule)
        beats.append(case.waves(field, *case.times(graph)))
    wave, sinus = zip(*beats, strict=True)
    save(dest, wave=np.stack(wave), sinus=np.stack(sinus), site=case.sites)


def shape(paths: Paths, name: str) -> None:
    """固定平均躯干，复用正式方向和增宽判定。旧时间窗的结果仅供核对原始记录。"""
    dest = paths.root / f"regions/shape-{name}.json"
    if dest.exists():
        return
    torso = load_torso(paths.data, 0)
    heart = paths.heart(name)
    case = patient(
        heart, torso, paths.grid(torso, 0), alignment(heart, paths.heart("average"))
    )
    results = {}
    for rule in RULES:
        graph = Propagation(heart, case.tissue, rule)
        records, blocks, end = pacing_records(case, graph)
        row = assess(records, blocks, end)
        area = np.stack([wave[INDEPENDENT, 30:170].sum(axis=1) for wave in records])
        row.update({k + "_old": v for k, v in pacing_directions(area).items()})
        net = blocks[1][INDEPENDENT, 30:170].sum(axis=1)
        row["left_old"] = bool(
            net[2] < 0 and net[7] > 0 and row["left_width"] - row["normal"] >= 30
        )
        results[rule.name] = row
    write_json(dest, results)


def locations(heart: Heart, split: bool) -> list[np.ndarray]:
    """先取流出道高低两处，分侧试验再各分间隔与外壁。最后一组为心尖。"""
    endocardium = heart.fast & heart.right
    distance = heart.valve_distance
    valve = np.linalg.norm(heart.nodes - heart.marks[1], axis=1)
    height = heart.coords.z
    high = (
        endocardium
        & np.isin(heart.site, np.arange(6, 14))
        & (distance > 5)
        & (distance < 15)
    )
    low = (
        endocardium & (valve < 60) & (distance > 25) & (distance < 40) & (height > 0.6)
    )
    septum = endocardium & heart.mesh_left
    apex = endocardium & (height < np.quantile(height[endocardium], 0.03))
    if split:
        return [high & septum, high & ~septum, low & septum, low & ~septum, apex]
    return [
        high,
        low,
        septum & (height > 0.45) & (height < 0.6),
        septum & (height > 0.2) & (height < 0.35),
        apex,
    ]


def pacing(heart: Heart, number: int, split: bool) -> np.ndarray:
    """每个区域抽四点，再抽两套传导参数。分侧时只有候选不足四点才放回抽样。"""
    rng = np.random.default_rng([12, number])
    sources = np.concatenate(
        [
            rng.choice(np.flatnonzero(mask), 4, replace=not split or mask.sum() < 4)
            for mask in locations(heart, split)
        ]
    )
    tissues = [draw(rng)[1] for _ in range(2)]
    if not split:
        height = heart.coords.z
        basal = (
            heart.fast
            & heart.right
            & heart.mesh_left
            & (height > 0.65)
            & (height < 0.85)
        )
        sources = np.r_[sources, rng.choice(np.flatnonzero(basal), 4)]
    left = heart.fast & ~heart.right
    results = []
    for tissue in tissues:
        for rule in RULES:
            times = Propagation(heart, tissue, rule).pace(sources)
            widths = np.quantile(times, 0.99, axis=1).reshape(-1, 4).mean(1)
            if not split:
                apex = times[16:20][:, left]
                onset = np.quantile(apex, 0.005, axis=1)
                span = np.quantile(apex, 0.99, axis=1) - onset
                crossing = np.quantile(times[20:][:, left], 0.005, axis=1)
                widths = np.r_[widths, onset.mean(), span.mean(), crossing.mean()]
            results.append(widths)
    return np.array(results).reshape(2, len(RULES), -1)


def normal(heart: Heart, number: int) -> np.ndarray:
    """正常激动另起同种子随机流，先抽传导参数，记录两侧内膜的分位差和全程。"""
    rng = np.random.default_rng([12, number])
    spans = []
    for _ in range(2):
        tissue = draw(rng)[1]
        for rule in RULES:
            times = earliest(Propagation(heart, tissue, rule).branches())
            row = []
            for side in (heart.right, ~heart.right):
                values = times[heart.fast & side]
                row.extend(
                    [
                        np.quantile(values, 0.99) - np.quantile(values, 0.005),
                        np.ptp(values),
                    ]
                )
            spans.append(row)
    return np.array(spans).reshape(2, len(RULES), 4)


def pace(paths: Paths, number: int) -> None:
    """二十颗心脏各自保存原区域、间隔侧和正常激动的时长。"""
    dest = paths.root / f"regions/pace-{number}.npz"
    if not dest.exists():
        heart = paths.heart(f"ct{number:02}")
        save(
            dest,
            pace=pacing(heart, number, False),
            split=pacing(heart, number, True),
            normal=normal(heart, number),
        )
