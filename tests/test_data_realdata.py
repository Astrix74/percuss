"""用本地试验组核对分拍名单和宽度。"""

from pathlib import Path

import numpy as np
import pytest

from percuss.data.pilot import read_pilot
from percuss.signal.prepare import duration

pytestmark = pytest.mark.realdata


def test_pilot() -> None:
    """核对试验组的分拍名单和真人宽度。"""
    pilot = read_pilot(Path("data"), Path("runs"))
    assert set(pilot.excluded) == {"708534", "793530", "852429", "907714"}
    assert (len(pilot.ids), pilot.left.sum(), pilot.has_sinus.sum()) == (80, 17, 80)
    groups = [pilot.ectopic[~pilot.left], pilot.ectopic[pilot.left], pilot.sinus]
    assert [np.median([duration(x) for x in group]) for group in groups] == [
        105,
        103,
        56,
    ]
