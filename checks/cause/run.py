"""哪些因素使右侧部位的差别偏大？uv run python -m checks cause 可分项续算配对试验，只把汇总写入 docs/research/cause.json。"""

import json
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import torch

from checks.cause import (
    PARTS,
    anova,
    chest,
    factors,
    fast_layer,
    learning,
    paired,
    population,
    regions,
    spread,
    torso,
    volume,
)
from checks.cause.cases import LEFT, RIGHT, Paths
from checks.cause.stats import Cohort
from percuss.run import record, write_json
from percuss.simulate.library import current_library, load_library
from percuss.sources import HEARTS

OUTPUT = Path("docs/research/cause.json")


def on_gpu(paths: Paths) -> None:
    """显卡单独占一个进程，每次只解一位虚拟病人的一套网格。"""
    chest.lungs(paths.data, paths.root / "torso")
    for number in range(78):
        torso.compute(paths, number)
    for number in volume.FINE_CASES:
        torso.compute(paths, number, 2)


def tasks(paths: Paths, parts: set[str]) -> Iterable[Callable[[], None]]:
    """每位虚拟病人或每颗心脏一个任务，已完整写出的结果直接复用。"""
    # 两种体积网格耗时最长，先分给一个进程，其余进程只用处理器。
    if "torso" in parts:
        yield partial(on_gpu, paths)
    if "factors" in parts:
        for number in range(78):
            if not (paths.root / f"factors/{number}.npz").exists():
                yield partial(factors.compute, paths, number)
    if "regions" in parts:
        for number in range(1, 21):
            if not (paths.root / f"regions/pace-{number}.npz").exists():
                yield partial(regions.pace, paths, number)
        for name in HEARTS:
            if not (paths.root / f"regions/shape-{name}.json").exists():
                yield partial(regions.shape, paths, name)
        for number in range(78):
            if not (paths.root / f"regions/people-{number}.npz").exists():
                yield partial(regions.people, paths, number)


def simulate(paths: Paths, parts: set[str], jobs: int) -> None:
    """处理器最多三路并行。两种体积网格在同一块显卡上依次求解。"""
    pending = list(tasks(paths, parts))
    if jobs == 1 or len(pending) <= 1:
        for task in pending:
            task()
    else:
        with ProcessPoolExecutor(jobs) as pool:
            futures = [pool.submit(task) for task in pending]
            for future in futures:
                future.result()


def cause(
    paths: Paths, archive: Path, diagnosis: Path, jobs: int, part: str | None
) -> None:
    """完整运行时从空汇总开始。单项运行只更新对应小节，保留其余小节。"""
    parts = {part} if part else set(PARTS)
    result = json.loads(OUTPUT.read_text()) if part and OUTPUT.exists() else {}
    torch.set_num_threads(1)
    with record(paths.root, "cause", part=part, jobs=jobs) as timing:
        cohort = Cohort.read(archive, diagnosis)
        right = cohort.side(RIGHT)
        result["people"] = {
            "all": len(cohort.x),
            "pilot": len(cohort.pilot.site),
            "right": len(right.x),
            "left": len(cohort.side(LEFT).x),
        }
        simulate(paths, parts, jobs)
        calculations: dict[str, Callable[[], dict]] = {
            "factors": partial(paired.factors, paths, right),
            "regions": partial(fast_layer.analyze, paths, cohort),
            "torso": partial(volume.analyze, paths, cohort),
        }
        if parts & {"population", "anova"}:
            sample = population.LibrarySample.read(paths)
            calculations["population"] = partial(population.analyze, sample, right)
            calculations["anova"] = partial(anova.analyze, sample, right)
            library = sample.library
        elif parts & {"learning", "spread"}:
            library = load_library(current_library(paths.runs)[0])
        else:
            library = None
        if library is not None:
            calculations["learning"] = partial(learning.analyze, library, right)
            calculations["spread"] = partial(spread.analyze, paths, library, cohort)
        for section in PARTS:
            if section in parts:
                start = perf_counter()
                result[section] = calculations[section]()
                timing[section] = perf_counter() - start
                print(f"{section} 汇总用时 {timing[section]:.1f} 秒。", flush=True)
        write_json(
            OUTPUT, {key: result[key] for key in ("people", *PARTS) if key in result}
        )
        print(f"已写入 {OUTPUT}。")
