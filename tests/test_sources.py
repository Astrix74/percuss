"""检查断点续传与压缩包成员的路径限制。"""

import hashlib
import io
import stat
import tarfile
from pathlib import Path
from urllib.request import Request
from zipfile import ZipFile, ZipInfo

import pytest

from percuss import sources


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

    monkeypatch.setattr(sources, "urlopen", open_request)
    sources.download(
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
            sources.check_zip(archive)
    source = tmp_path / "heart.tar.gz"
    with tarfile.open(source, "w:gz") as tar:
        member = tarfile.TarInfo(name)
        if link:
            member.type = tarfile.SYMTYPE
        tar.addfile(member)
    with pytest.raises(ValueError, match="不安全"):
        sources.heart_vtk(source)
