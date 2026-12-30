"""从两份公开原件生成同一批人的短窗、逐拍长窗和分层标签。"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from percuss.data.otva import rows
from percuss.data.pilot import pilot_ids
from percuss.infer.waves import Waves
from percuss.learn.data import Dataset
from percuss.signal.beats import Windows, paired_windows
from percuss.study.records import (
    SourceError,
    labels,
    read_archive,
    signal_array,
    verify_sources,
)


def records(archive: Path, diagnosis: Path) -> tuple[Dataset, list[Windows]]:
    """固定试验组在前，组内按原件编号排序，两类心跳齐全的人才进入训练表。"""
    verify_sources(archive, diagnosis)
    ids, pairs = read_archive(
        archive, lambda stream: paired_windows(signal_array(stream)), include_pilot=True
    )
    keep = np.array([p is not None for p in pairs])
    keys = np.array(ids)[keep]
    targets = labels(rows(diagnosis), keys)
    test = ~np.isin(keys, pilot_ids())
    valid = [p for p in pairs if p is not None]
    data = Dataset.build(valid, targets["left"], targets["site"], test)
    if (len(test), test.sum(), (data.labels.site[test] >= 0).sum()) != (314, 234, 202):
        raise SourceError("双拍人数或已知部位人数与公布的不符。")
    return data, valid


def dataset(archive: Path, diagnosis: Path) -> Dataset:
    """只需标准输入时丢弃未归一的各次心跳。"""
    return records(archive, diagnosis)[0]


def alternatives(archive: Path, pairs: list[Windows]) -> tuple[Waves, Waves]:
    """先在原幅度上取长窗中位早搏，再从毫秒波形另取逐拍短窗。"""
    median = [replace(p, pvc=np.median(p.pvc, axis=0, keepdims=True)) for p in pairs]
    _, short = read_archive(
        archive,
        lambda stream: paired_windows(signal_array(stream), compact=True),
        include_pilot=True,
    )
    compact = [p for p in short if p is not None]
    if len(compact) != len(pairs) or any(
        not np.array_equal(a.short, b.short)
        for a, b in zip(pairs, compact, strict=True)
    ):
        raise SourceError("逐拍短窗和长窗选中的记录或心跳组不一致。")
    return Waves.multiple(median), Waves.multiple(compact)
