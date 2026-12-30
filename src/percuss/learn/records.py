"""从两份公开原件生成同一批人的短窗、逐拍长窗和分层标签。"""

from pathlib import Path

import numpy as np

from percuss.data.otva import rows
from percuss.data.pilot import pilot_ids
from percuss.learn.data import Dataset
from percuss.signal.beats import paired_windows
from percuss.study.records import (
    SourceError,
    labels,
    read_archive,
    signal_array,
    verify_sources,
)


def dataset(archive: Path, diagnosis: Path) -> Dataset:
    """固定试验组在前，组内按原件编号排序，两类心跳齐全的人才进入训练表。"""
    verify_sources(archive, diagnosis)
    ids, pairs = read_archive(
        archive, lambda stream: paired_windows(signal_array(stream)), include_pilot=True
    )
    keep = np.array([p is not None for p in pairs])
    keys = np.array(ids)[keep]
    targets = labels(rows(diagnosis), keys)
    test = ~np.isin(keys, pilot_ids())
    data = Dataset.build(
        [p for p in pairs if p is not None], targets["left"], targets["site"], test
    )
    if (len(test), test.sum(), (data.labels.site[test] >= 0).sum()) != (314, 234, 202):
        raise SourceError("双拍人数或已知部位人数与公布的不符。")
    return data
