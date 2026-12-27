"""生成第九节的考试世界，先独立重建零改动病例并逐位核对存档。"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial import KDTree

from percuss.anatomy.heart import Heart, load_heart, section
from percuss.anatomy.patient import Pose, alignment, draw, patient, position
from percuss.anatomy.sites import PATCH_SITE, sites
from percuss.anatomy.torso import Torso, load_torso
from percuss.data.fetch import heart_vtk, verified
from percuss.infer.library import SEED, assignments, current_library, split_cases
from percuss.infer.training import exam_inputs, training_directory
from percuss.physics.activation import Activation, Tissue, earliest
from percuss.physics.ecg import ecg
from percuss.physics.leadfield import Grid, cached_boundary
from percuss.physics.simulation import PHYSICS_VERSION, Case, collect, generate, origins
from percuss.run import save, write_json
from percuss.signal.prepare import prepare


@dataclass(frozen=True)
class Fold:
    """保留原考试顺序和分块中心，六种训练都沿用同一组编号。"""

    number: int
    folder: Path
    training: np.ndarray
    exam: np.ndarray
    centers: np.ndarray

    @property
    def weight(self) -> Path:
        """给出正式 2 倍单折权重，检查时始终以只读方式载入。"""
        return self.folder / f"fold-{self.number}.safetensors"


def audit_root(runs: Path) -> Path:
    """按生成物理版本隔离波形、训练断点和统计结果。"""
    return runs / "audit" / PHYSICS_VERSION


def folds(runs: Path) -> list[Fold]:
    """从第二阶段读取五折名单，并按原解剖分组规则独立检查。"""
    library, settings = current_library(runs)
    if settings["patients"] != 4500 or not settings["use_sinus"]:
        raise ValueError("第一批检查需要 4500 人和含正常心跳的正式模型")
    source = training_directory(library, 4500, True)
    cases = assignments(4500)
    hearts = np.array([c.heart for c in cases])
    torsos = np.array([c.torso for c in cases])
    partitions = []
    for f in range(5):
        path = source / f"fold-{f}"
        train, exam = split_cases(hearts, torsos, f)
        with np.load(path / "exam.npz", allow_pickle=False) as z:
            if (
                str(z["physics_version"]) != PHYSICS_VERSION
                or not z["use_sinus"]
                or z["strength"] != 2
            ):
                raise ValueError(f"第 {f} 折版本、输入或误差档不符")
            for name, expected in (
                ("training", train),
                ("exam", exam),
                ("heart", hearts[exam]),
                ("torso", torsos[exam]),
            ):
                np.testing.assert_array_equal(z[name], expected, err_msg=name)
            partitions.append(Fold(f, path, train, exam, z["centers"]))
    return partitions


def inputs(ectopic: np.ndarray, sinus: np.ndarray) -> np.ndarray:
    """每人的正常心跳只存一次，考试时再与其四十次早搏配对。"""
    return np.concatenate(
        (ectopic, np.broadcast_to(sinus[:, None], ectopic.shape)), axis=2
    ).reshape(-1, 16, 40)


def predict(weight: Path, x: np.ndarray) -> np.ndarray:
    """按原考试批量对单个模型做前向计算，不加载真人校准。"""
    import torch
    from safetensors.torch import load_file

    from percuss.infer.network import network, probabilities

    torch.set_num_threads(1)
    model = network()
    model.load_state_dict(load_file(str(weight)))
    return probabilities(model.eval(), x)


def require_identical(actual: np.ndarray, expected: np.ndarray, fold: int) -> None:
    """零改动概率任何一位不同都禁止进入后续世界和训练。"""
    if (
        actual.shape != expected.shape
        or actual.dtype != expected.dtype
        or actual.tobytes() != expected.tobytes()
    ):
        raise ValueError(f"第 {fold} 折零改动未能逐位复现，停止检查")


def verify_zero(data: Path, runs: Path, parts: list[Fold], jobs: int) -> list[Case]:
    """用原始输入从头计算零改动，续跑仍须从权重重做五折验收。"""
    root = audit_root(runs)
    base = root / "base"
    all_cases = assignments(4500)
    cases = [all_cases[int(i)] for part in parts for i in part.exam]
    missing = [c for c in cases if not (base / f"{c.index}.npz").is_file()]
    if missing:
        generate(data, runs, base, missing, SEED, jobs)
    checks = []
    for part in parts:
        batch = collect(base, part.exam)
        x = exam_inputs(inputs(batch["ectopic"], batch["sinus"]), part.number, True)
        prob = predict(part.weight, x)
        with np.load(part.folder / "exam.npz", allow_pickle=False) as original:
            require_identical(prob, original["probability"], part.number)
            np.testing.assert_array_equal(
                batch["site"].ravel(), PATCH_SITE[original["labels"]]
            )
        checks.append(
            {
                "fold": part.number,
                "patients": len(part.exam),
                "entries": prob.size,
                "identical": True,
            }
        )
        print(f"零改动第 {part.number} 折 {prob.size} 个概率逐位一致。", flush=True)
    write_json(root / "zero.json", checks)
    return cases


# 六项混合的先后次序固定，和病人的姿势、起点抽样使用独立的随机序列。
MIX = ("low", "upright", "slow", "no_entry", "cut", "plateau")
CHANGES = ("v25", "v50", "swap", *MIX, "entry7", "entry9", "mix3", "all6")
ANGLES = {f"name{degree:+d}": degree for degree in (30, -30, 60, -60)}
WORLDS = ("base", *CHANGES, *ANGLES)


def changes(name: str, index: int) -> frozenset[str]:
    """给每个编号独立选定混合项，重跑或改变进程数都得到相同结果。"""
    if name == "mix3":
        rng = np.random.default_rng([7, index])
        return frozenset(rng.choice(MIX, 3, replace=False))
    if name == "all6":
        return frozenset(MIX)
    return frozenset((name,))


def moved(pose: Pose, flags: frozenset[str]) -> Pose:
    """按第 9.2 节只改变指定的姿势分量，混合世界可同时降低和转动。"""
    if "low" in flags:
        pose = replace(pose, up=pose.up - 25)
    if "upright" in flags:
        pose = replace(pose, x=pose.x + 15.5, y=pose.y - 8.5, z=pose.z + 1.5)
    return pose


def raised(torso: Torso, electrodes: np.ndarray, height: int) -> np.ndarray:
    """在心脏已经放好后只把 V1 和 V2 移高，再投回最近的三角面心。"""
    out = electrodes.copy()
    skin = torso.centers
    index = KDTree(skin, leafsize=16).query(out[3:5] + [0, 0, height])[1]
    out[3:5] = skin[index]
    return out


def arrival(
    heart: Heart,
    tissue: Tissue,
    source: np.ndarray,
    rng: np.random.Generator,
    flags: frozenset[str],
) -> np.ndarray:
    """按指定图规则求四十次早搏及一次正常激动，所有图从同一出发点状态抽样。"""
    if "cut" in flags:
        heart = replace(
            heart,
            cavity_distance=np.where(
                heart.valve_distance <= 20, np.inf, heart.cavity_distance
            ),
        )
    if "slow" in flags:
        tissue = replace(tissue, speed=0.7 * tissue.speed)
    if "no_entry" in flags:
        tissue = replace(tissue, entry=-np.inf)
    if "entry7" in flags or "entry9" in flags:
        tissue = replace(tissue, entry=0.7 if "entry7" in flags else 0.9)
    graph = Activation(heart, tissue)
    return np.vstack((graph.pace(source), earliest(graph.branches(rng))))


def signals(
    times: np.ndarray, weights: np.ndarray, slope: float
) -> tuple[np.ndarray, np.ndarray]:
    """将共享的激动和权重组合成正式的八导联输入，末行只算一次正常心跳。"""
    beats = np.stack([prepare(ecg(weights, t, slope)).signal for t in times[:-1]])
    normal = prepare(ecg(weights, times[-1], slope), "sinus").signal
    return beats, normal


def variants(
    root: Path, case: Case, heart: Heart, mean: Heart, torso: Torso, grid: Grid
) -> None:
    """一人一次抽样，按相同传导合并计算，姿势相同的病例复用导联权重。"""
    by_graph: dict[frozenset[str], list[tuple[Path, frozenset[str]]]] = {}
    for name in CHANGES:
        dest = root / name / f"{case.index}.npz"
        if dest.exists():
            continue
        flags = changes(name, case.index)
        key = flags.intersection(("slow", "no_entry", "cut", "entry7", "entry9"))
        by_graph.setdefault(key, []).append((dest, flags))
    rng = np.random.default_rng([SEED, case.index])
    pose, tissue = draw(rng)
    electrodes = torso.jitter(rng)
    source = origins(heart, rng)
    with np.load(root / "base" / f"{case.index}.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(source, z["source"])
        np.testing.assert_array_equal(electrodes.ravel(), z["traits"][-27:])
    state = rng.bit_generator.state
    align = alignment(heart, mean)
    # 先按未动电极的躯干定位。变动两枚电极时连放置坐标都无需重新求解。
    poses: dict[Pose, tuple[np.ndarray, np.ndarray, float]] = {}
    fields: dict[tuple[Pose, int], np.ndarray] = {}
    for key, group in by_graph.items():
        rng.bit_generator.state = state
        times = arrival(heart, tissue, source, rng, key)
        for path, flags in group:
            p = moved(pose, flags)
            if p not in poses:
                poses[p] = position(heart, torso, align, p)
            rot, shift, _ = poses[p]
            height = 25 if "v25" in flags else 50 if "v50" in flags else 0
            if (p, height) not in fields:
                e = raised(torso, electrodes, height) if height else electrodes
                potential = grid.potential(e, heart.fine @ rot.T + shift)
                fields[p, height] = (heart.transfer.T @ potential.T).T
            weights = fields[p, height]
            if "swap" in flags:
                weights = weights[[1, 0, 2, 3, 4, 5, 6, 7, 8]]
            slope = tissue.slope + (0.5 if "plateau" in flags else 0.0)
            pvc, normal = signals(times, weights, slope)
            save(path, ectopic=pvc, sinus=normal, changes=np.array(sorted(flags)))
        del times


def torso_worlds(data: Path, runs: Path, cases: list[Case]) -> None:
    """按躯干复用体表分解和网格，每完成一个世界即保存该人的两种波形。"""
    index = cases[0].torso
    torso = load_torso(data, index)
    grid = Grid(cached_boundary(torso, runs / "fields" / f"{index}.npz"))
    mean = load_heart(runs / "hearts/average.npz")
    last = monotonic()
    for j, case in enumerate(cases, 1):
        heart = load_heart(runs / "hearts" / f"{case.heart}.npz")
        variants(audit_root(runs), case, heart, mean, torso, grid)
        if monotonic() - last > 48:
            print(f"错的世界，躯干 {index} 已生成 {j}/{len(cases)} 人。", flush=True)
            last = monotonic()


def one_body(data: Path, runs: Path, indices: list[int]) -> None:
    """单一身体只求一次权重，仍按原编号抽传导、消耗电极扰动并在平均心脏抽起点。"""
    dest = audit_root(runs) / "one_body"
    torso = load_torso(data, 0)
    heart = load_heart(runs / "hearts/average.npz")
    grid = Grid(cached_boundary(torso, runs / "fields/0.npz"))
    align = alignment(heart, heart)
    typical = patient(heart, torso, grid, align)
    last = monotonic()
    for j, index in enumerate(indices, 1):
        rng = np.random.default_rng([SEED, index])
        _, tissue = draw(rng)
        rng.normal(0, 8, torso.electrodes.shape)
        source = origins(heart, rng)
        times = arrival(heart, tissue, source, rng, frozenset())
        pvc, normal = signals(times, typical.weights, tissue.slope)
        save(
            dest / f"{index}.npz",
            ectopic=pvc,
            sinus=normal,
            site=heart.site[source],
            source=source,
            position=(heart.nodes[source] - heart.marks[0]) @ align.T,
        )
        if monotonic() - last > 48:
            print(
                f"单一身体，从编号 {indices[0]} 起已生成 {j}/{len(indices)} 人。",
                flush=True,
            )
            last = monotonic()


def make_waves(data: Path, runs: Path, cases: list[Case], jobs: int) -> None:
    """仅补齐未完成的人，优先计算考试世界，随后计算单一身体训练库。"""
    root = audit_root(runs)
    grouped: dict[int, list[Case]] = {}
    for case in cases:
        if any(not (root / name / f"{case.index}.npz").is_file() for name in CHANGES):
            grouped.setdefault(case.torso, []).append(case)
    missing = [i for i in range(4500) if not (root / "one_body" / f"{i}.npz").is_file()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [
            pool.submit(torso_worlds, data, runs, group) for group in grouped.values()
        ]
        tasks.extend(
            pool.submit(one_body, data, runs, missing[i::jobs])
            for i in range(min(jobs, len(missing)))
        )
        for j, task in enumerate(as_completed(tasks), 1):
            task.result()
            print(f"波形任务已完成 {j}/{len(tasks)} 组。", flush=True)


def relabel(data: Path, runs: Path, heart_name: str) -> dict[str, np.ndarray]:
    """从原始四面体的两瓣膜点重建方向，确认全节点零移动无误后才偏转界线。"""
    raw = heart_vtk(verified(data, "hearts", heart_name + ".tar.gz"))
    points = section(raw, "POINTS", 3)
    cells = section(raw, "CELLS", 5, dtype=np.int32)[:, 1:]
    tags = section(raw, "SCALARS ID", count=len(cells), dtype=np.int32)
    valves = [points[np.unique(cells[tags == tag])] for tag in (9, 10)]
    with np.load(runs / "hearts" / f"{heart_name}.npz", allow_pickle=False) as h:
        args = (h["nodes"], h["right"], h["rho"], *valves)
        np.testing.assert_array_equal(sites(*args), h["site"], err_msg=heart_name)
    return {name: sites(*args, right_angle=angle) for name, angle in ANGLES.items()}


def naming(data: Path, runs: Path, base: dict[str, np.ndarray]) -> None:
    """每种命名只保存重算的真值，波形和网络预测都从零改动读取。"""
    root = audit_root(runs)
    if all((root / name / "labels.npz").is_file() for name in ANGLES):
        return
    by_name = {name: np.empty_like(base["site"]) for name in ANGLES}
    for heart in np.unique(base["heart"]):
        mask = base["heart"] == heart
        for name, labels in relabel(data, runs, str(heart)).items():
            by_name[name][mask] = labels[base["source"][mask]]
        print(f"{heart} 零偏转全节点标签一致。", flush=True)
    for name, labels in by_name.items():
        save(root / name / "labels.npz", site=labels, source=base["source"])
