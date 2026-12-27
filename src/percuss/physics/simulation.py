"""批量生成物理检查和训练共用的心跳，按躯干复用导联场。"""

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np

from percuss.anatomy.heart import Heart, load_heart, prepare_heart, wall_path
from percuss.anatomy.patient import Patient, alignment, patient
from percuss.anatomy.torso import load_torso
from percuss.physics.activation import Activation, earliest
from percuss.physics.ecg import ecg
from percuss.physics.leadfield import Grid, cached_boundary
from percuss.run import save
from percuss.signal.prepare import prepare

PHYSICS_VERSION = "endocardium-v2"


def physics_root(runs: Path) -> Path:
    """传播规则变更时切换版本，旧的体积对照、起搏和虚拟波形都留在原地。"""
    return runs / "physics" / PHYSICS_VERSION


def range_name(shift: np.ndarray | None) -> str:
    """按实际参数偏移区分起始与微调结果，方向检查的通过与否不影响波形。"""
    if shift is None:
        return "base"
    digest = sha256(np.asarray(shift, dtype="<f8").tobytes()).hexdigest()
    return "adjusted-" + digest[:16]


@dataclass(frozen=True)
class Case:
    """用编号独立确定解剖和随机种子，不依赖运行顺序。"""

    index: int
    heart: str
    torso: int


def origins(heart: Heart, rng: np.random.Generator) -> np.ndarray:
    """每个流出道部位抽两个起点，另外十四个来自其他部位的内外表面。"""
    groups = [np.flatnonzero(heart.site == label) for label in range(13)]
    other = np.flatnonzero(
        (heart.site >= 13) & ((heart.cavity_distance < 4) | (heart.coords.rho > 0.75))
    )
    return np.concatenate(
        [rng.choice(group, 2) for group in groups] + [rng.choice(other, 14)]
    )


def simulate(
    person: Patient, rng: np.random.Generator, sources: np.ndarray
) -> dict[str, np.ndarray]:
    """一套导联权重合成多个早搏和一个正常心跳，保留节点和相对位置。"""
    heart = person.heart
    graph = Activation(heart, person.tissue)
    times = graph.pace(sources)
    sinus = earliest(graph.branches(rng))

    def waveform(at: np.ndarray) -> np.ndarray:
        """在统一处理前合成十二导联心电图。"""
        return ecg(person.weights, at, person.tissue.slope)

    return {
        "ectopic": np.stack([prepare(waveform(t)).signal for t in times]),
        "sinus": prepare(waveform(sinus), "sinus").signal,
        "source": sources,
        "site": heart.site[sources],
        "position": heart.nodes[sources] - heart.marks[0],
        "trait_names": np.array(list(person.traits)),
        "traits": np.array(list(person.traits.values())),
    }


def prepare_models(data: Path, runs: Path, names: list[str], jobs: int) -> None:
    """并行准备尚未处理的心脏，限制内存密集的预处理任务数。"""
    if not 1 <= jobs <= 5:
        raise ValueError("计算进程数量应为 1 至 5")
    for key in (
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[key] = "1"
    todo = [
        name
        for name in dict.fromkeys(["average", *names])
        if not (runs / "hearts" / f"{name}.npz").exists()
        or not wall_path(runs / "hearts" / f"{name}.npz").exists()
    ]
    if todo:
        with ProcessPoolExecutor(max_workers=min(jobs, 3)) as pool:
            futures = [pool.submit(prepare_heart, data, runs, name) for name in todo]
            for i, future in enumerate(as_completed(futures), 1):
                print(f"心脏 {i}/{len(todo)}  {future.result().stem}", flush=True)


def work(
    data: Path,
    runs: Path,
    folder: Path,
    cases: list[Case],
    seed: int,
    shift: np.ndarray | None = None,
    labels: np.ndarray | None = None,
) -> None:
    """在一个躯干上顺序运行，保存单人检查点，中断后只补缺失的人。"""
    remaining = [case for case in cases if not (folder / f"{case.index}.npz").exists()]
    if not remaining:
        return
    index = remaining[0].torso
    torso = load_torso(data, index)
    grid = Grid(cached_boundary(torso, runs / "fields" / f"{index}.npz"))
    mean = load_heart(runs / "hearts/average.npz")
    last = monotonic()
    for count, case in enumerate(remaining, 1):
        heart = (
            mean
            if case.heart == "average"
            else load_heart(runs / "hearts" / f"{case.heart}.npz")
        )
        rng = np.random.default_rng([seed, case.index])
        center = shift[case.index] if shift is not None and shift.ndim == 2 else shift
        person = patient(heart, torso, grid, alignment(heart, mean), rng, center)
        if labels is None:
            sources = origins(heart, rng)
        else:
            sources = np.array(
                [
                    rng.choice(np.flatnonzero(heart.site == label))
                    for label in labels[case.index]
                ]
            )
        result = simulate(person, rng, sources)
        save(
            folder / f"{case.index}.npz",
            **result,
            heart=np.array(case.heart),
            torso=np.array(index),
        )
        if monotonic() - last > 48:
            print(f"躯干 {index} 已生成 {count}/{len(remaining)} 人", flush=True)
            last = monotonic()


def generate(
    data: Path,
    runs: Path,
    folder: Path,
    cases: list[Case],
    seed: int,
    jobs: int,
    shift: np.ndarray | None = None,
    labels: np.ndarray | None = None,
    on_complete: Callable[[], None] | None = None,
) -> None:
    """把相同躯干的病例送给同一进程，进程上限为五。"""
    groups: dict[int, list[Case]] = {}
    for case in cases:
        groups.setdefault(case.torso, []).append(case)
    prepare_models(data, runs, [case.heart for case in cases], jobs)
    with ProcessPoolExecutor(max_workers=min(jobs, len(groups))) as pool:
        tasks = {
            pool.submit(work, data, runs, folder, batch, seed, shift, labels): idx
            for idx, batch in groups.items()
        }
        for count, future in enumerate(as_completed(tasks), 1):
            future.result()
            if on_complete is not None:
                on_complete()
            print(f"躯干 {tasks[future]} 完成，共 {count}/{len(groups)} 个", flush=True)


def collect(folder: Path, indices: range) -> dict[str, np.ndarray]:
    """按固定编号重组成批数据，禁止载入 Python 对象。"""
    columns: dict[str, list[np.ndarray]] = {}
    for index in indices:
        with np.load(folder / f"{index}.npz", allow_pickle=False) as item:
            for key in item.files:
                columns.setdefault(key, []).append(item[key])
    return {key: np.stack(items) for key, items in columns.items()}
