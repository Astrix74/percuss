"""在内存里读取公开压缩包和诊断表，核对编号和标签，不解压到磁盘。"""

import csv
import re
import warnings
from collections import Counter
from collections.abc import Callable, Iterable
from io import TextIOWrapper
from pathlib import Path, PurePosixPath
from typing import TextIO
from zipfile import BadZipFile, ZipFile, ZipInfo

import numpy as np

from percuss.anatomy.sites import NAMES
from percuss.data.otva import rows
from percuss.data.pilot import pilot_ids
from percuss.signal.beats import choose, split
from percuss.signal.prepare import LEADS
from percuss.sources import SOURCES, check_zip, matches

Arrays = dict[str, np.ndarray]
WAVES = "PVCVTRawECGData.zip"
DIAGNOSIS = "Diagnosis.xlsx"
SITES = {name: i for i, name in enumerate(NAMES[:13])}
SITES.update({"": -1, "LCC-RCC Ommisure": 2})


def pilot_table(data: Path) -> list[dict[str, str]]:
    """读取试验组的诊断表，拒绝多出或缺少的记录。"""
    with (data / "otva/pilot_labels.csv").open(encoding="utf-8-sig") as stream:
        table = list(csv.DictReader(stream))
    if sorted(row["HospitalID"] for row in table) != sorted(pilot_ids()):
        raise ValueError("试验组诊断表与固定名单不符")
    return sorted(table, key=lambda row: int(row["HospitalID"]))


class Problems(ValueError):
    """异常消息只含分类计数，不带编号或原始内容，逐条明细另存在属性里。"""

    def __init__(self, details: list[dict[str, str]]):
        """保留逐条问题供排查，向命令行只报告类别和数量。"""
        self.details = details
        counts = Counter(row["category"] for row in details)
        super().__init__("，".join(f"{k} {v} 处" for k, v in counts.items()))


def labels(table: Iterable[dict[str, str]], ids: np.ndarray) -> Arrays:
    """一次核对所有考试病人的侧别和部位。空部位只用于左右。"""
    wanted = set(ids)
    issues = []
    found = {}
    for row in table:
        key = row["HospitalID"]
        if key not in wanted:
            continue
        if key in found:
            issues.append({"id": key, "category": "诊断表编号重复"})
        side = row.get("LeftRight", "")
        if side not in ("Left", "Right"):
            issues.append({"id": key, "category": "左右记录缺失或无效"})
        left = side == "Left"
        if "Sublocation" not in row:
            issues.append({"id": key, "category": "诊断表缺少部位列"})
        name = row.get("Sublocation", "")
        site = SITES.get(name)
        if site is None:
            issues.append({"id": key, "category": "部位未知", "site": name})
        elif side in ("Left", "Right") and site >= 0 and (site < 6) != left:
            issues.append({"id": key, "category": "部位与左右矛盾", "site": name})
        found[key] = (left, site)
    for key in ids:
        if key not in found:
            issues.append({"id": str(key), "category": "缺少诊断记录"})
    if issues:
        raise Problems(issues)
    return {
        "left": np.array([found[k][0] for k in ids]),
        "site": np.array([found[k][1] for k in ids]),
    }


class SourceError(ValueError):
    """公开文件缺失或内容不符，消息可以直接显示给使用者。"""


class RecordError(ValueError):
    """可公开的记录错误类别，不带文件名或原始数值。"""


def signal_array(stream: TextIO) -> np.ndarray:
    """恢复统一的十二导联顺序，拒绝缺失和非有限数。"""
    header = [s.strip().lower() for s in next(csv.reader(stream))]
    if len(header) != 12 or set(header) != {name.lower() for name in LEADS}:
        raise RecordError("导联缺失或名称异常")
    order = [header.index(name.lower()) for name in LEADS]
    signal = np.genfromtxt(stream, delimiter=",", usecols=order, loose=False).T
    if signal.ndim != 2 or signal.shape[0] != 12:
        raise RecordError("心电记录形状异常")
    if np.isnan(signal).any():
        raise RecordError("记录缺数值")
    if not np.isfinite(signal).all():
        raise RecordError("心电记录数值异常")
    return signal


def beats(stream: TextIO) -> tuple[np.ndarray, bool, bool]:
    """沿用试验组的分拍、统一处理和导联顺序。缺失时保留空位和标志。"""
    signal = signal_array(stream)
    pvc, sinus = choose(split(signal))
    x = np.zeros((16, 40), dtype=np.float32)
    if pvc:
        x[:8] = pvc.beat("ectopic").signal
    if sinus:
        x[8:] = sinus.beat("sinus").signal
    if not np.isfinite(x).all():
        raise RecordError("心跳处理后出现非有限数")
    return x, pvc is not None, sinus is not None


def pack(ids: list[str], records: list[tuple[np.ndarray, bool, bool]]) -> Arrays:
    """每位病人保留同一个行号，包括没有早搏的病人。"""
    x, pvc, sinus = map(np.array, zip(*records))
    return {"ids": np.array(ids), "x": x, "has_pvc": pvc, "has_sinus": sinus}


def cohort(data: Path) -> Arrays:
    """读取试验组 84 人的心跳和标签，其中 80 人两种心跳齐全，用于校准和拟合对照。"""
    table = pilot_table(data)
    ids = [row["HospitalID"] for row in table]
    records = []
    for key in ids:
        with (data / "otva/pilot" / f"{key}.csv").open(encoding="utf-8-sig") as stream:
            records.append(beats(stream))
    result = pack(ids, records)
    if (result["has_pvc"] & result["has_sinus"]).sum() != 80:
        raise ValueError("两种心跳齐全的试验组人数应为 80")
    return {**result, **labels(table, result["ids"])}


def extract(path: Path, *, include_pilot: bool = False) -> Arrays:
    """先核对固定分组与编号，再按编号读检验组，复算对照时同时读取试验组。"""
    return pack(*read_archive(path, beats, include_pilot=include_pilot))


def read_archive[T](
    path: Path, read: Callable[[TextIO], T], *, include_pilot: bool
) -> tuple[list[str], list[T]]:
    """统一检查文件名和固定分组，按相同顺序向每种提取程序传入单份记录。"""
    with ZipFile(path) as archive:
        check_zip(archive)
        files: dict[str, ZipInfo] = {}
        issues = []
        for item in archive.infolist():
            name = PurePosixPath(item.filename)
            if name.suffix.lower() != ".csv" or name.name.startswith("._"):
                continue
            matches = re.findall(r"(?<!\d)\d+(?!\d)", name.stem)
            if (
                len(matches) != 1
                or not matches[0].isascii()
                or (len(matches[0]) > 1 and matches[0].startswith("0"))
            ):
                issues.append({"file": item.filename, "category": "心电编号格式异常"})
                continue
            key = matches[0]
            if key in files:
                issues.append(
                    {"id": key, "file": item.filename, "category": "心电编号重复"}
                )
                continue
            files[key] = item
        ids = sorted(set(files) - set(pilot_ids()), key=int)
        if len(ids) != 250:
            issues.append({"category": "去掉试验组后人数不符", "count": str(len(ids))})
        if include_pilot:
            pilot = sorted(pilot_ids(), key=int)
            if not set(pilot) <= files.keys():
                raise SourceError("原始压缩包缺少试验组记录。")
            ids = pilot + ids
        records = []
        for key in ids:
            try:
                # 空文件等警告会带出压缩包内的文件名，和解析错误一起汇总。
                with (
                    warnings.catch_warnings(action="error"),
                    archive.open(files[key]) as raw,
                    TextIOWrapper(raw, encoding="utf-8-sig") as stream,
                ):
                    records.append(read(stream))
            except RecordError as error:
                issues.append({"id": key, "category": str(error)})
            except (
                ArithmeticError,
                ValueError,
                StopIteration,
                IndexError,
                csv.Error,
                OSError,
                BadZipFile,
                RuntimeError,
                Warning,
            ):
                issues.append({"id": key, "category": "记录格式或分拍异常"})
        if issues:
            raise Problems(issues)
    return ids, records


def verify_sources(archive: Path, diagnosis: Path) -> None:
    """打开两份公开原件前核对校验值。"""
    for path, name in ((archive, WAVES), (diagnosis, DIAGNOSIS)):
        if not matches(path, SOURCES["otva"][name]["md5"]):
            raise SourceError(f"{name} 缺失或校验失败，请提供原始文件。")


def _read(archive: Path, diagnosis: Path, *, include_pilot: bool) -> Arrays:
    """在打开两份文件前核对校验值，按同一顺序对齐波形与标签。"""
    verify_sources(archive, diagnosis)
    data = extract(archive, include_pilot=include_pilot)
    return {**data, **labels(rows(diagnosis), data["ids"])}


def people(archive: Path, diagnosis: Path) -> Arrays:
    """只读取检验组，供小考场和逐对部位比较使用。"""
    return _read(archive, diagnosis, include_pilot=False)


def cohorts(archive: Path, diagnosis: Path) -> tuple[Arrays, Arrays]:
    """从同一批已核对的来源中取回试验组、检验组，不依赖本地缓存。"""
    rows = _read(archive, diagnosis, include_pilot=True)
    n = len(pilot_ids())
    pilot = {k: v[:n] for k, v in rows.items()}
    if (pilot["has_pvc"] & pilot["has_sinus"]).sum() != 80:
        raise SourceError("两种心跳齐全的试验组人数应为 80")
    return pilot, {k: v[n:] for k, v in rows.items()}
