"""独占写入终考资料和凭据，供冻结、恢复和评分时核验。"""

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

Arrays = dict[str, np.ndarray]


def sha(path: Path) -> str:
    """大文件分块计算 SHA-256，不把整个压缩包读入内存。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seal(path: Path, content: dict, *, arrays: bool = False) -> str:
    """独占创建并同步文件，未写完时也不允许第二个进程覆盖。"""
    with path.open("xb") as stream:
        if arrays:
            np.savez(stream, allow_pickle=False, **content)
        else:
            stream.write(
                (
                    json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n"
                ).encode()
            )
        stream.flush()
        os.fchmod(stream.fileno(), 0o400)
        os.fsync(stream.fileno())
    return sha(path)


def read_only(path: Path, expected: str | None = None) -> None:
    """拒绝链接、可写文件和内容变化。"""
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_mode & 0o222
        or (expected and sha(path) != expected)
    ):
        raise ValueError(f"{path.name} 缺失、可写或校验失败")


def load(path: Path) -> Arrays:
    """逐人数据只读入数值和字符串数组，禁止 pickle。"""
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def sync_directory(path: Path) -> None:
    """先确认目录已记下文件名，再进行依赖这次改名的下一步。"""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path: Path, content: dict) -> None:
    """只把完整的只读凭据放到正式位置。中断留下的临时文件不参与判断。"""
    with TemporaryDirectory(dir=path.parent, prefix=".writing-") as folder:
        staged = Path(folder) / path.name
        seal(staged, content)
        os.link(staged, path)
        sync_directory(path.parent)


def timed(**fields: object) -> dict:
    """所有起止、失败与重试记录使用 UTC 时间。"""
    return {"time": datetime.now(UTC).isoformat(), **fields}


def stamp(path: Path, **fields: object) -> None:
    """开始标记从创建那一刻起就有效，写完并同步后才允许读数据或评分。"""
    seal(path, timed(**fields))
    sync_directory(path.parent)
