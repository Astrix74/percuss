"""仅按试验名单逐个打开记录，为物理与倒推提供同一份真人输入。"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from percuss.anatomy.sites import NAMES
from percuss.run import save
from percuss.signal.beats import choose, read_csv, split


def pilot_ids() -> tuple[str, ...]:
    """从安装包或源码内固定的名单读取公开编号，忽略数据目录中的额外记录。"""
    path = Path(__file__).with_name("pilot_patients.json")
    if not path.exists():
        path = Path(__file__).resolve().parents[3] / "study/pilot_patients.json"
    ids = tuple(map(str, json.loads(path.read_text())))
    if len(ids) != 84 or len(set(ids)) != 84 or not all(key.isdecimal() for key in ids):
        raise ValueError("试验名单不完整")
    return ids


@dataclass(frozen=True)
class Pilot:
    """保存有可信早搏的记录及未检出名单，缺少正常心跳时保留零输入。"""

    ids: np.ndarray
    excluded: np.ndarray
    left: np.ndarray
    site: np.ndarray
    ectopic: np.ndarray
    sinus: np.ndarray
    has_sinus: np.ndarray


def site_index(name: str) -> int:
    """将公开表中的别名映射到内部编号，空白部位仅用于左右评分。"""
    if name.startswith("LCC-RCC"):
        return 2
    return NAMES.index(name) if name in NAMES else -1


def read_pilot(data: Path, runs: Path) -> Pilot:
    """按固定名单分拍，另存各类中位波形供逐例核查。"""
    root = data / "otva"
    allowed = pilot_ids()
    with (root / "pilot_labels.csv").open(encoding="utf-8-sig") as stream:
        labels = {
            row["HospitalID"]: row
            for row in csv.DictReader(stream)
            if row["HospitalID"] in allowed
        }
    if set(labels) != set(allowed):
        raise ValueError("试验标签与固定名单不符")
    records = []
    skipped = []
    for i, key in enumerate(allowed):
        row = labels[key]
        if row["LeftRight"] not in ("Left", "Right"):
            raise ValueError("试验组侧别缺失")
        path = root / "pilot" / (key + ".csv")
        cache = runs / "beats" / f"{i:02}.npz"
        if not cache.exists() or cache.stat().st_mtime_ns < path.stat().st_mtime_ns:
            groups = split(read_csv(path))
            pvc, sinus = choose(groups)
            # 检查图以名单序号标识，避免在图片文件名里包含病人编号。
            save(
                cache,
                groups=np.asarray([g.median for g in groups]),
                choice=np.array(
                    [2 if g is pvc else 1 if g is sinus else 0 for g in groups]
                ),
                bounds=np.asarray([[g.start, g.end, g.count, g.valid] for g in groups]),
                ectopic=pvc.beat("ectopic").signal if pvc else np.empty(0),
                sinus=sinus.beat("sinus").signal
                if sinus
                else np.zeros((8, 40), dtype=np.float32),
            )
        with np.load(cache, allow_pickle=False) as result:
            if not result["ectopic"].size:
                skipped.append(key)
                continue
            records.append(
                (
                    key,
                    row["LeftRight"] == "Left",
                    site_index(row["Sublocation"]),
                    result["ectopic"],
                    result["sinus"],
                    bool(np.any(result["sinus"])),
                )
            )
    if not records:
        raise ValueError("试验组没有可信早搏")
    ids, left, site, ectopic, sinus, has_sinus = map(np.array, zip(*records))
    return Pilot(ids, np.array(skipped), left, site, ectopic, sinus, has_sinus)
