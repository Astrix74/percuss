"""检查试验组名单怎样限制真人记录的提取范围。"""

import hashlib
from pathlib import Path
from zipfile import ZipFile

import pytest

from percuss import sources
from percuss.data import otva
from percuss.data.pilot import pilot_ids


def test_pilot_filter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """合成两份记录，只有获准的一份能被解压和写入标签。"""
    assert len(pilot_ids()) == 84
    root = tmp_path / "otva"
    root.mkdir()
    table = root / "Diagnosis.xlsx"
    waves = root / "PVCVTRawECGData.zip"
    with ZipFile(table, "w") as archive:
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            """<worksheet><sheetData>
        <row><c r="A1"><v>HospitalID</v></c><c r="B1"><v>LeftRight</v></c><c r="C1"><v>Sublocation</v></c></row>
        <row><c r="A2"><v>101</v></c><c r="B2"><v>Left</v></c><c r="C2"><v>LCC</v></c></row>
        <row><c r="A3"><v>102</v></c><c r="B3"><v>Right</v></c></row>
        </sheetData></worksheet>""",
        )
    with ZipFile(waves, "w") as archive:
        archive.writestr("records/101.csv", "signal")
        archive.writestr("records/102.csv", "unused")
    from percuss.cli import fetch as fetch_command

    for path in (table, waves):
        monkeypatch.setitem(
            sources.SOURCES["otva"][path.name],
            "md5",
            hashlib.md5(path.read_bytes()).hexdigest(),
        )
    monkeypatch.setattr(otva, "pilot_ids", lambda: ("101",))
    monkeypatch.setattr(
        sources, "urlopen", lambda *a, **k: pytest.fail("测试不应发出网络请求")
    )
    fetch_command(["otva"], data=tmp_path, runs=tmp_path / "runs")
    assert (root / "pilot/101.csv").read_text() == "signal"
    assert not (root / "pilot/102.csv").exists()
    labels = (root / "pilot_labels.csv").read_text()
    assert "101,Left,LCC" in labels and "102" not in labels
