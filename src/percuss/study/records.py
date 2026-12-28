"""在内存里分拍，逐步核对压缩包和诊断表，不经过试验组的心跳缓存。"""

import csv
import re
from collections import defaultdict
from collections.abc import Iterable
from io import TextIOWrapper
from pathlib import Path, PurePosixPath
from typing import TextIO
from zipfile import ZipFile, ZipInfo

import numpy as np

from percuss.anatomy.sites import NAMES
from percuss.data.fetch import check_zip
from percuss.data.otva import rows
from percuss.data.pilot import pilot_ids
from percuss.signal.beats import choose, split
from percuss.signal.prepare import LEADS

WAVES = "PVCVTRawECGData.zip"
DIAGNOSIS = "Diagnosis.xlsx"
SITES = {name: i for i, name in enumerate(NAMES[:13])}
SITES.update({"": -1, "LCC-RCC Ommisure": 2})


def pilot_table(data: Path) -> list[dict[str, str]]:
    """演练只接收固定 84 人的表，拒绝多出来的记录。"""
    with (data / "otva/pilot_labels.csv").open(encoding="utf-8-sig") as stream:
        table = list(csv.DictReader(stream))
    if sorted(row["HospitalID"] for row in table) != sorted(pilot_ids()):
        raise ValueError("试验组诊断表与固定名单不符")
    return sorted(table, key=lambda row: int(row["HospitalID"]))


def partition(table: list[dict[str, str]]) -> list[str]:
    """演练按侧别和部位依次抽人，再按剩余编号升序补足 42 人，返回拟合名单。"""
    strata: dict[tuple[str, int], list[str]] = defaultdict(list)
    for row in table:
        strata[row["LeftRight"], SITES[row["Sublocation"]]].append(row["HospitalID"])
    rng = np.random.default_rng(20261228)
    held = set()
    for key in sorted(strata):
        ids = sorted(strata[key], key=int)
        held.update(rng.choice(ids, len(ids) // 2, replace=False))
    rest = sorted(set(pilot_ids()) - held, key=int)
    held.update(rng.choice(rest, 42 - len(held), replace=False))
    return [i for i in rest if i not in held]


def labels(table: Iterable[dict[str, str]], ids: np.ndarray) -> dict[str, np.ndarray]:
    """只接受每人一行、部位已知且与侧别相符的记录。空部位只用于左右。"""
    wanted = set(ids)
    found = {}
    for row in table:
        key = row["HospitalID"]
        if key not in wanted:
            continue
        if key in found or row["LeftRight"] not in ("Left", "Right"):
            raise ValueError("诊断表编号重复或侧别不明")
        left = row["LeftRight"] == "Left"
        site = SITES.get(row["Sublocation"])
        if site is None or (site >= 0 and (site < 6) != left):
            raise ValueError("部位未知或与侧别冲突")
        found[key] = (left, site)
    if set(found) != wanted:
        raise ValueError("诊断表缺少考试病人")
    return {
        "left": np.array([found[k][0] for k in ids]),
        "site": np.array([found[k][1] for k in ids]),
    }


def beats(stream: TextIO) -> tuple[np.ndarray, bool, bool]:
    """沿用试验组的分拍、统一处理和导联顺序。缺失时保留空位和标志。"""
    header = [s.strip().lower() for s in next(csv.reader(stream))]
    order = [header.index(name.lower()) for name in LEADS]
    if len(header) != 12 or len(set(header)) != 12:
        raise ValueError("记录必须有十二个不同导联")
    signal = np.genfromtxt(stream, delimiter=",", usecols=order).T
    if signal.ndim != 2 or signal.shape[0] != 12 or not np.isfinite(signal).all():
        raise ValueError("心电记录形状或数值异常")
    pvc, sinus = choose(split(signal))
    x = np.zeros((16, 40), dtype=np.float32)
    if pvc:
        x[:8] = pvc.beat("ectopic").signal
    if sinus:
        x[8:] = sinus.beat("sinus").signal
    if not np.isfinite(x).all():
        raise ValueError("心跳处理后出现非有限数")
    return x, pvc is not None, sinus is not None


def pack(
    ids: list[str], records: list[tuple[np.ndarray, bool, bool]]
) -> dict[str, np.ndarray]:
    """每位病人保留同一个行号，包括没有早搏的病人。"""
    x, pvc, sinus = map(np.array, zip(*records))
    return {"ids": np.array(ids), "x": x, "has_pvc": pvc, "has_sinus": sinus}


def cohort(data: Path, rehearsal: bool) -> dict[str, np.ndarray]:
    """冻结时单独准备拟合组，在演练中只读取未参加假考试者的心电图。"""
    table = pilot_table(data)
    ids = partition(table) if rehearsal else sorted(pilot_ids(), key=int)
    records = []
    for key in ids:
        with (data / "otva/pilot" / f"{key}.csv").open(encoding="utf-8-sig") as stream:
            records.append(beats(stream))
    result = pack(ids, records)
    if (result["has_pvc"] & result["has_sinus"]).sum() != (40 if rehearsal else 80):
        raise ValueError("可用于拟合的试验人数与协议不符")
    return {**result, **labels(table, result["ids"])}


def extract(path: Path, fit_ids: np.ndarray, rehearsal: bool) -> dict[str, np.ndarray]:
    """先核对唯一编号和人数，再依次从压缩包读心电图，不解压到磁盘。"""
    with ZipFile(path) as archive:
        check_zip(archive)
        files: dict[str, ZipInfo] = {}
        for item in archive.infolist():
            name = PurePosixPath(item.filename)
            if name.suffix.lower() != ".csv" or name.name.startswith("._"):
                continue
            matches = re.findall(r"(?<!\d)\d+(?!\d)", name.stem)
            if (
                len(matches) != 1
                or matches[0] in files
                or str(int(matches[0])) != matches[0]
            ):
                raise ValueError("心电记录的编号不唯一")
            files[matches[0]] = item
        ids = sorted(set(files) - set(fit_ids), key=int)
        if len(ids) != (42 if rehearsal else 250):
            raise ValueError("去掉拟合组后考试人数或编号不符")
        if rehearsal and set(ids) != set(pilot_ids()) - set(fit_ids):
            raise ValueError("演练只能用试验组中的另一半")
        records = []
        for key in ids:
            with (
                archive.open(files[key]) as raw,
                TextIOWrapper(raw, encoding="utf-8-sig") as stream,
            ):
                records.append(beats(stream))
    return pack(ids, records)


def diagnoses(path: Path, ids: np.ndarray) -> dict[str, np.ndarray]:
    """只在第二步读取工作表，把标签排成与第一步相同的顺序。"""
    return labels(rows(path), ids)
