"""核对公开数据并支持断点续传，所有读取器都先检查清单。"""

import hashlib
import shutil
import stat
import tarfile
import time
import tomllib
import zipfile
from http.client import IncompleteRead
from pathlib import Path, PureWindowsPath
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

SOURCES = tomllib.loads(Path(__file__).with_name("sources.toml").read_text())
HEARTS = tuple(name.removesuffix(".tar.gz") for name in SOURCES["hearts"])


def matches(path: Path, expected: str) -> bool:
    """在访问网格或发布下载结果前核对文件的 MD5。"""
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest() == expected


def verified(data: Path, group: str, name: str) -> Path:
    """读取时只接受来源清单中的完整文件。"""
    path = data / group / name
    if not matches(path, SOURCES[group][name]["md5"]):
        raise ValueError(f"{path} 缺失或校验失败，请先运行 percuss fetch {group}")
    return path


def download(url: str, target: Path, md5: str) -> None:
    """从临时文件长度续传，服务器忽略 Range 时从头写。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    if matches(target, md5):
        return
    part = target.with_name(target.name + ".part")
    if not part.exists() and target.exists():
        shutil.copyfile(target, part)
    last = time.monotonic()
    for attempt in range(5):
        if matches(part, md5):
            break
        start = part.stat().st_size if part.exists() else 0
        request = Request(url, headers={"Range": f"bytes={start}-"} if start else {})
        try:
            with urlopen(request, timeout=40) as response:
                resume = response.status == 206
                if resume and not response.headers.get("Content-Range", "").startswith(
                    f"bytes {start}-"
                ):
                    raise ValueError("服务器返回的分段起点有误")
                size = response.headers.get("Content-Length")
                expected = (start if resume else 0) + int(size) if size else None
                with part.open("ab" if resume else "wb") as output:
                    while block := response.read(256 * 1024):
                        output.write(block)
                        if time.monotonic() - last > 50:
                            print(
                                f"{target.name} 已下载 {output.tell() / 1e6:.1f} MB",
                                flush=True,
                            )
                            last = time.monotonic()
                    if expected and output.tell() < expected:
                        raise OSError("下载提前结束")
            if matches(part, md5):
                break
            if attempt:
                raise ValueError(f"{target.name} 校验失败")
            part.unlink()
        except (OSError, IncompleteRead) as exc:
            if isinstance(exc, HTTPError) and exc.code == 416 and part.exists():
                part.unlink()
            elif attempt == 4:
                raise
            print(f"{target.name} 下载中断，准备重试（{attempt + 1}/5）", flush=True)
            time.sleep(2**attempt)
    if not matches(part, md5):
        raise ValueError(f"{target.name} 校验失败")
    part.replace(target)


def fetch_group(data: Path, group: str) -> None:
    """按用户点名的类别下载，读取试验组不会触发下载。"""
    if group not in SOURCES:
        raise ValueError(f"不支持的数据类别 {group}")
    for name, source in SOURCES[group].items():
        file = quote(source["file"])
        url = (
            f"https://api.figshare.com/v2/file/download/{file}"
            if group == "otva"
            else f"https://zenodo.org/records/{source['record']}/files/{file}?download=1"
        )
        download(url, data / group / name, source["md5"])
        print(f"{name} 校验通过", flush=True)


def safe_name(name: str, link: bool) -> None:
    """在取出压缩包成员前拒绝越界路径和链接。"""
    path = PureWindowsPath(name)
    if link or path.anchor or ".." in path.parts:
        raise ValueError(f"拒绝不安全的压缩包成员 {name}")


def check_zip(archive: zipfile.ZipFile) -> None:
    """逐个检查 ZIP 成员，供躯干与试验组共用。"""
    for member in archive.infolist():
        safe_name(member.filename, stat.S_ISLNK(member.external_attr >> 16))


def heart_vtk(path: Path) -> bytes:
    """只在内存中解出单个心脏的 VTK 文件。"""
    with tarfile.open(path, "r:gz") as archive:
        files = []
        for member in archive:
            safe_name(member.name, not (member.isfile() or member.isdir()))
            if member.isfile() and member.name.endswith(".vtk"):
                files.append(member)
        if len(files) != 1:
            raise ValueError("心脏包必须包含一个 VTK 文件")
        stream = archive.extractfile(files[0])
        if stream is None:
            raise ValueError("网格不可读")
        return stream.read()
