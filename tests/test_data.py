"""用内存中的小文件检查下载、压缩包边界和试验名单，不访问网络。"""

import hashlib
import io
import stat
import tarfile
from pathlib import Path
from urllib.request import Request
from zipfile import ZipFile, ZipInfo

import pytest

from percuss.data import fetch, otva
from percuss.data.pilot import pilot_ids


@pytest.mark.parametrize("partial", [True, False])
def test_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partial: bool) -> None:
    """服务器支持或忽略分段请求时，最终文件都必须逐字节一致。"""
    content = b"small test file"
    target = tmp_path / "model.tar.gz"
    target.write_bytes(content[:4])

    class Response(io.BytesIO):
        """用字节流模拟有分段标头的 HTTP 响应。"""

        status: int
        headers: dict[str, str]

    def open_request(request: Request, timeout: int) -> io.BytesIO:
        """模拟远端返回的内容和分段标头。"""
        assert request.get_header("Range") == "bytes=4-"
        assert target.read_bytes() == content[:4]
        result = Response(content[4:] if partial else content)
        result.status = 206 if partial else 200
        result.headers = {"Content-Range": "bytes 4-14/15"} if partial else {}
        return result

    monkeypatch.setattr(fetch, "urlopen", open_request)
    fetch.download(
        "https://example.invalid/test", target, hashlib.md5(content).hexdigest()
    )
    assert (
        target.read_bytes() == content and not (tmp_path / "model.tar.gz.part").exists()
    )


@pytest.mark.parametrize(
    "name,link",
    [("/tmp/a", False), ("../bad", False), (r"C:\bad", False), ("plain", True)],
)
def test_reject_archives(tmp_path: Path, name: str, link: bool) -> None:
    """ZIP 和 TAR 都不能借链接或路径逃离下载目录。"""
    with ZipFile(io.BytesIO(), "w") as archive:
        info = ZipInfo(name)
        if link:
            info.external_attr = stat.S_IFLNK << 16
        archive.writestr(info, "a")
        with pytest.raises(ValueError, match="不安全"):
            fetch.check_zip(archive)
    source = tmp_path / "heart.tar.gz"
    with tarfile.open(source, "w:gz") as tar:
        member = tarfile.TarInfo(name)
        if link:
            member.type = tarfile.SYMTYPE
        tar.addfile(member)
    with pytest.raises(ValueError, match="不安全"):
        fetch.heart_vtk(source)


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
            fetch.SOURCES["otva"][path.name],
            "md5",
            hashlib.md5(path.read_bytes()).hexdigest(),
        )
    monkeypatch.setattr(otva, "pilot_ids", lambda: ("101",))
    monkeypatch.setattr(
        fetch, "urlopen", lambda *a, **k: pytest.fail("测试不应发出网络请求")
    )
    fetch_command(["otva"], data=tmp_path, runs=tmp_path / "runs")
    assert (root / "pilot/101.csv").read_text() == "signal"
    assert not (root / "pilot/102.csv").exists()
    labels = (root / "pilot_labels.csv").read_text()
    assert "101,Left,LCC" in labels and "102" not in labels
