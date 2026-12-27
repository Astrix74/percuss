"""从已校验的公开文件中仅提取固定试验名单，正式检查不会自动运行下载。"""

import csv
import re
from collections.abc import Iterator
from io import StringIO
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree
from zipfile import ZipFile

from percuss.data.fetch import check_zip, verified
from percuss.data.pilot import pilot_ids


def rows(path: Path) -> Iterator[dict[str, str]]:
    """逐行读诊断表第一张工作表的文本和数值，保留空白单元格的位置。"""
    with ZipFile(path) as archive:
        check_zip(archive)
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            strings = ["".join(item.itertext()) for item in root.findall("{*}si")]
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        header = {}
        for row in sheet.findall(".//{*}row"):
            values = {}
            for cell in row.findall("{*}c"):
                column = cell.attrib["r"].rstrip("0123456789")
                value = cell.findtext("{*}v") or ""
                if cell.get("t") == "s":
                    value = strings[int(value)]
                elif cell.get("t") == "inlineStr":
                    value = "".join(cell.itertext())
                values[column] = value.strip()
            if not header:
                header = values
            else:
                yield {name: values.get(k, "") for k, name in header.items()}


def extract_pilot(
    archive_path: Path, labels_path: Path, root: Path, ids: tuple[str, ...]
) -> None:
    """只打开名单中对应的 CSV，并把诊断表裁为三列，避免解压其他人的波形。"""
    fields = ["HospitalID", "LeftRight", "Sublocation"]
    records = {
        row["HospitalID"]: row for row in rows(labels_path) if row["HospitalID"] in ids
    }
    if set(records) != set(ids):
        raise ValueError("诊断表中缺少试验组记录")
    with ZipFile(archive_path) as archive:
        check_zip(archive)
        files = {}
        for member in archive.infolist():
            name = PurePosixPath(member.filename)
            if name.suffix.lower() != ".csv" or name.name.startswith("._"):
                continue
            for key in re.findall(r"(?<!\d)\d+(?!\d)", name.stem):
                if key in ids:
                    if key in files:
                        raise ValueError("压缩包中同一编号对应多份记录")
                    files[key] = member
        if set(files) != set(ids):
            raise ValueError("压缩包中缺少试验记录")
        (root / "pilot").mkdir(parents=True, exist_ok=True)
        table = StringIO()
        writer = csv.DictWriter(table, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for key in ids:
            target = root / "pilot" / f"{key}.csv"
            tmp = target.with_suffix(".part")
            tmp.write_bytes(archive.read(files[key]))
            tmp.replace(target)
            writer.writerow(records[key])
        temp = root / "pilot_labels.csv.part"
        temp.write_text(table.getvalue(), encoding="utf-8")
        temp.replace(root / "pilot_labels.csv")


def install_pilot(data: Path) -> None:
    """只由用户显式调用的 fetch otva 命令准备试验记录。"""
    extract_pilot(
        verified(data, "otva", "PVCVTRawECGData.zip"),
        verified(data, "otva", "Diagnosis.xlsx"),
        data / "otva",
        pilot_ids(),
    )
