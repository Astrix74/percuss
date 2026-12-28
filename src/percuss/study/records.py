"""在内存里分拍，逐步核对压缩包和诊断表，不经过试验组的心跳缓存。"""

import csv
import re
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterable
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
from percuss.sources import check_zip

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


class Problems(ValueError):
    """只把分类计数放进异常消息。明细由本次尝试单独保存。"""

    def __init__(self, details: list[dict[str, str]]):
        """保留逐条问题供归档，向命令行只报告类别和数量。"""
        self.details = details
        counts = Counter(row["category"] for row in details)
        super().__init__("，".join(f"{k} {v} 处" for k, v in counts.items()))


def labels(table: Iterable[dict[str, str]], ids: np.ndarray) -> dict[str, np.ndarray]:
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


class RecordError(ValueError):
    """可公开的记录错误类别，不带文件名或原始数值。"""


def beats(stream: TextIO) -> tuple[np.ndarray, bool, bool]:
    """沿用试验组的分拍、统一处理和导联顺序。缺失时保留空位和标志。"""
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
    pvc, sinus = choose(split(signal))
    x = np.zeros((16, 40), dtype=np.float32)
    if pvc:
        x[:8] = pvc.beat("ectopic").signal
    if sinus:
        x[8:] = sinus.beat("sinus").signal
    if not np.isfinite(x).all():
        raise RecordError("心跳处理后出现非有限数")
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
        ids = sorted(set(files) - set(fit_ids), key=int)
        if len(ids) != (42 if rehearsal else 250):
            issues.append({"category": "去掉拟合组后人数不符", "count": str(len(ids))})
        if rehearsal and set(ids) != set(pilot_ids()) - set(fit_ids):
            raise Problems([*issues, {"category": "演练名单不符"}])
        records = []
        for key in ids:
            try:
                # 空文件等警告会带出压缩包内的文件名，和解析错误一起汇总。
                with (
                    warnings.catch_warnings(action="error"),
                    archive.open(files[key]) as raw,
                    TextIOWrapper(raw, encoding="utf-8-sig") as stream,
                ):
                    records.append(beats(stream))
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
    return pack(ids, records)


def diagnoses(path: Path, ids: np.ndarray) -> dict[str, np.ndarray]:
    """只在第二步读取工作表，把标签排成与第一步相同的顺序。"""
    return labels(rows(path), ids)
