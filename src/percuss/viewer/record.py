"""逐行校验用户的十二导联 CSV，保留研究读取函数原有的缺值处理方式。"""

import csv
import math
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np

from percuss.signal.beats import AFTER_MS, BEFORE_MS, WINDOW_MS
from percuss.signal.prepare import LEADS


@dataclass(frozen=True)
class Recording:
    """保存标准导联顺序的波形、整数采样率和文件内的模拟标记。"""

    signal: np.ndarray
    fs: int
    simulated: bool

    @property
    def duration(self) -> float:
        """用每路样本数和采样率计算秒数。"""
        return self.signal.shape[1] / self.fs

    @property
    def duration_warning(self) -> str | None:
        """以训练和检验用过的 314 份双拍记录为参照。"""
        if not 2.8955 <= self.duration <= 59.321:
            return "时长超出训练和检验用过的范围（2.8955 至 59.321 秒）。"
        return None


def number(row: list[str], index: int, name: str, line: int) -> float:
    """拒绝空值、非数字和无穷值，错误消息只保留行号和列名。"""
    if index >= len(row) or not row[index].strip():
        raise ValueError(f"第 {line} 行的 {name} 列缺少数值。")
    try:
        value = float(row[index])
    except ValueError:
        raise ValueError(f"第 {line} 行的 {name} 列须填写数字。") from None
    if not math.isfinite(value):
        raise ValueError(f"第 {line} 行的 {name} 列须填写有限数值。")
    return value


def sampling(times: array, fs: int | None, header: int) -> int:
    """按秒核对每次采样，允许时间戳舍入到微秒。"""
    t = np.frombuffer(times, dtype=float)
    if t.size < 2:
        raise ValueError(f"第 {header + 1} 行的 time 列数据不足，无法核对采样率。")
    intervals = np.diff(t)
    if fs is None:
        # 相邻两个时间戳的舍入误差可能方向相反。先剔除明显异常的间隔再求平均。
        typical = np.abs(intervals - np.median(intervals)) <= 2e-6
        step = float(intervals[typical].mean()) if typical.any() else 0
        if not 1 / 4001 <= step <= 1 / 499:
            raise ValueError(
                f"第 {header + 2} 行的 time 列对应的采样率须为 500 至 4000 Hz。"
            )
        fs = round(1 / step)
    bad = np.flatnonzero(abs((t[1:] - t[0]) - np.arange(1, t.size) / fs) > 1.0001e-6)
    if bad.size or not 500 <= fs <= 4000:
        line = header + 2 + (int(bad[0]) if bad.size else 0)
        raise ValueError(
            f"第 {line} 行的 time 列须等间隔，且与 500 至 4000 Hz 的采样率一致。"
        )
    return fs


def parse(stream: TextIO, fs: int | None) -> Recording:
    """按列名选取十二导联，边读边限制记录长度，避免保存整份文本。"""
    if fs is not None and not 500 <= fs <= 4000:
        raise ValueError("--fs 采样率须为 500 至 4000 Hz。")
    reader = csv.reader(stream, strict=True)
    first = next(reader, [])
    simulated = first == ["# 模拟数据"]
    names = next(reader, []) if simulated else first
    header = max(1, reader.line_num)
    columns = [name.strip().lower() for name in names]
    positions = {}
    for name in [*LEADS, "time"]:
        key = name.lower()
        if key == "time" and fs is not None and key not in columns:
            continue
        if key not in columns:
            reason = "，请用 --fs 指定采样率" if key == "time" else ""
            raise ValueError(f"第 {header} 行缺少 {name} 列{reason}。")
        if columns.count(key) > 1:
            raise ValueError(f"第 {header} 行的 {name} 列重复。")
        positions[name] = columns.index(key)
    time_index = positions.pop("time", None)
    times = array("d")
    values = array("d")
    count = 0
    for row in reader:
        line = reader.line_num
        if time_index is not None:
            times.append(number(row, time_index, "time", line))
        if len(row) > len(columns):
            raise ValueError(f"第 {line} 行的第 {len(columns) + 1} 列没有列名。")
        for name, index in positions.items():
            values.append(number(row, index, name, line))
        count += 1
        if count > 600 * (fs or 4000):
            raise ValueError(f"第 {line} 行的十二导联记录时长已超过 10 分钟。")
    if time_index is not None:
        fs = sampling(times, fs, header)
    assert fs is not None
    if count * 1000 < WINDOW_MS * fs:
        raise ValueError(
            f"第 {reader.line_num} 行的十二导联记录时长不足 {WINDOW_MS} ms。"
            f"完整分拍窗口需要峰前 {BEFORE_MS} ms 和峰后 {AFTER_MS} ms。"
        )
    if count > 600 * fs:
        raise ValueError(
            f"第 {header + 600 * fs + 1} 行的十二导联记录时长已超过 10 分钟。"
        )
    return Recording(
        np.frombuffer(values, dtype=float).reshape(-1, 12).T, fs, simulated
    )


def read(path: Path, fs: int | None) -> Recording:
    """读取 UTF-8 文件，避免在终端打印原始心电数据和文件路径。"""
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return parse(stream, fs)
    except (csv.Error, UnicodeError):
        raise ValueError("请检查 CSV 引号和 UTF-8 编码。") from None
    except OSError:
        raise ValueError("无法读取心电记录，请检查文件路径和权限。") from None
