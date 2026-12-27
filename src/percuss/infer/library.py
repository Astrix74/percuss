"""按固定病例编号生成案例库，每五十人一块，模拟考试同时留出心脏和躯干。"""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from percuss.data.fetch import HEARTS
from percuss.physics import simulation
from percuss.physics.simulation import Case, collect, generate
from percuss.run import save, write_json

SEED = 20261227
BLOCK = 50


def assignments(size: int, single: bool = False) -> list[Case]:
    """前五百二十人对应物理对照，其余按均衡的心脏和躯干组合依次生成。"""
    if single:
        return [Case(i, "average", 0) for i in range(size)]
    ct = HEARTS[7:]
    pairs = [(h, t) for t in range(26) for h in ct] * 4
    # 每折四颗留出心脏和五个留出躯干各组合五次，恰好一百人。
    pairs.extend((h, t) for t in range(1, 26) for h in ct if int(h[2:]) % 5 == t % 5)
    pairs.extend([(h, t) for t in range(26) for h in HEARTS[:7]] * 4)
    pairs.extend((ct[i % 20], i % 26) for i in range(41))
    pairs.extend((HEARTS[i % 7], i % 26) for i in range(51))
    # 一次扩容的新增患者继续循环覆盖全部解剖，已有编号不变。
    pairs.extend((HEARTS[i % 27], i % 26) for i in range(size - len(pairs)))
    return [Case(i, h, t) for i, (h, t) in enumerate(pairs[:size])]


def split_cases(
    hearts: np.ndarray, torsos: np.ndarray, fold: int
) -> tuple[np.ndarray, np.ndarray]:
    """只用两种解剖都没见过的人考试，只有一种被留出的人不进本折。"""
    held_heart = np.isin(hearts, [f"ct{i:02}" for i in range(1, 21) if i % 5 == fold])
    held_torso = (torsos != 0) & (torsos % 5 == fold)
    train = np.flatnonzero(~held_heart & ~held_torso)
    test = np.flatnonzero(held_heart & held_torso)[:100]
    if len(test) != 100:
        raise ValueError("案例不足以组成每折一百人的考试")
    return train, test


def plan(runs: Path) -> dict:
    """读取本次物理检查选择的参数，允许单独在新目录生成起始范围。"""
    path = runs / "check/physics.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    if result and result.get("physics_version") != simulation.PHYSICS_VERSION:
        raise ValueError("物理检查来自其他版本，请重新运行物理检查")
    if result and not result["eligible"]:
        raise ValueError("物理检查未通过，不能进入第二阶段")
    return {
        "physics_version": simulation.PHYSICS_VERSION,
        "seed": SEED,
        "shift": result.get("shift"),
        "use_sinus": result.get("use_sinus", True),
    }


def library_directory(runs: Path, settings: dict, single: bool = False) -> Path:
    """按物理版本和实际参数隔离案例库，输入是否含正常心跳只影响训练。"""
    kind = "single" if single else "library"
    suffix = simulation.range_name(settings["shift"])
    return runs / f"{kind}-{settings['physics_version']}-{suffix}"


def read_manifest(root: Path) -> dict:
    """所有模型和波形读取者都先核对物理版本，旧目录不能作新模型输入。"""
    config = json.loads((root / "manifest.json").read_text())
    if config.get("physics_version") != simulation.PHYSICS_VERSION:
        raise ValueError("案例库的物理版本不符，请重新生成")
    return config


def current_library(runs: Path, single: bool = False) -> tuple[Path, dict]:
    """按当前物理检查选定已完成的案例库和主模型所用导联。"""
    settings = plan(runs)
    root = library_directory(runs, settings, single)
    config = read_manifest(root)
    if any(config[key] != settings[key] for key in ("shift", "seed")):
        raise ValueError("案例库的参数与物理检查不符")
    config["use_sinus"] = settings["use_sinus"]
    return root, config


def block_path(root: Path, start: int, count: int) -> Path:
    """用首尾编号标识完整块，扩容时不会误用较短的尾块。"""
    return root / "blocks" / f"{start:05}-{start + count - 1:05}.npz"


def build(data: Path, runs: Path, size: int, jobs: int, single: bool = False) -> None:
    """先补齐缺失的单人结果，再按固定编号原子合并，断点不影响随机数。"""
    if size < 1:
        raise ValueError("虚拟病人数必须为正数")
    settings = plan(runs)
    root = library_directory(runs, settings, single)
    waveform_settings = {k: v for k, v in settings.items() if k != "use_sinus"}
    folder = root / "people"
    folder.mkdir(parents=True, exist_ok=True)
    meta = root / "settings.json"
    if meta.exists() and json.loads(meta.read_text()) != waveform_settings:
        raise ValueError("物理设置发生变化，请使用独立的运行目录")
    write_json(meta, waveform_settings)
    cases = assignments(size, single)
    pending = []
    blocks = []
    for start in range(0, size, BLOCK):
        end = min(start + BLOCK, size)
        path = block_path(root, start, end - start)
        if not path.exists():
            blocks.append((start, end, path))
            pending.extend(cases[start:end])
    if pending:
        if not single and (runs / "check/physics.json").exists():
            source = simulation.physics_root(runs) / simulation.range_name(
                settings["shift"]
            )
            for case in pending:
                path = folder / f"{case.index}.npz"
                original = source / path.name
                if case.index < 520 and original.exists() and not path.exists():
                    shutil.copyfile(original, path.with_suffix(".part"))
                    path.with_suffix(".part").replace(path)
        shift = None if settings["shift"] is None else np.array(settings["shift"])

        def flush() -> None:
            """只合并已经收齐全部患者的块，不依赖进程的完成顺序。"""
            for start, end, path in blocks:
                if path.exists() or not all(
                    (folder / f"{i}.npz").exists() for i in range(start, end)
                ):
                    continue
                block = collect(folder, range(start, end))
                save(path, **block)
                print(f"已写入案例 {start + 1}–{end}，每人四十次早搏", flush=True)

        flush()
        generate(data, runs, folder, pending, SEED, jobs, shift, on_complete=flush)
        if not all(path.exists() for _, _, path in blocks):
            raise ValueError("未能收齐所有案例块")
    write_json(root / "manifest.json", {"patients": size, "single": single, **settings})


@dataclass(frozen=True)
class Library:
    """保留按人排列的模拟波形、起点和解剖，分组在展开到早搏之前完成。"""

    ectopic: np.ndarray
    sinus: np.ndarray
    position: np.ndarray
    site: np.ndarray
    heart: np.ndarray
    torso: np.ndarray

    def inputs(self, use_sinus: bool) -> np.ndarray:
        """把每个人唯一的正常心跳与四十次早搏一一配对。"""
        normal = np.broadcast_to(self.sinus[:, None], self.ectopic.shape)
        return np.concatenate(
            (self.ectopic, normal if use_sinus else np.zeros_like(normal)), axis=2
        ).reshape(-1, 16, 40)


def load_library(root: Path) -> Library:
    """只读已经写完的数值块，缺少的块由 build 补齐。"""
    size = read_manifest(root)["patients"]
    arrays = {name: [] for name in Library.__dataclass_fields__}
    for start in range(0, size, BLOCK):
        count = min(BLOCK, size - start)
        with np.load(block_path(root, start, count), allow_pickle=False) as block:
            for name, parts in arrays.items():
                parts.append(block[name])
    return Library(**{key: np.concatenate(values) for key, values in arrays.items()})
