"""重新计算平均心脏，逐顶点、逐导联核对内嵌的参考数据。"""

import json
from pathlib import Path

import numpy as np
import pytest

from checks.reference import TARGET, generate
from percuss.anatomy.heart import load_heart
from percuss.anatomy.sites import NAMES
from percuss.physics.activation import Activation, Tissue


@pytest.mark.realdata
def test_reference_heart() -> None:
    """核对表面、瓣膜、起点、激动时间和模拟波形，包含所有十五个部位。"""
    expected = json.loads(TARGET.read_text())
    page = Path("src/percuss/viewer/report.html").read_text()
    assert TARGET.read_text() in page
    assert 4900 <= len(expected["triangles"]) // 3 <= 5100
    assert len(expected["valves"]) == 4
    assert set(expected["labels"]) == set(range(len(NAMES)))
    assert [case["name"] for case in expected["cases"]] == list(NAMES)
    actual = generate()
    assert actual == expected
    heart = load_heart(Path("runs/hearts/average.npz"))
    origins = np.array([c["node"] for c in expected["cases"]])
    assert np.array_equal(heart.site[origins], np.arange(len(NAMES)))
    times = Activation(heart, Tissue()).pace(origins)
    np.testing.assert_allclose(
        np.array([c["times"] for c in expected["cases"]]),
        times[:, expected["nodes"]],
        rtol=0,
        atol=0.000501,
    )
    assert all(len(c["wave"]) == 8 for c in expected["cases"])
