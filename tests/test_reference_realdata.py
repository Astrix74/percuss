"""重新计算平均心脏，逐顶点核对内嵌的参考数据。"""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import KDTree

from checks.pages.reference import TARGET, generate
from percuss.anatomy.heart import alignment, load_heart
from percuss.anatomy.sites import CHINESE, NAMES
from percuss.anatomy.torso import load_torso
from percuss.simulate.patient import Pose, position


@pytest.mark.realdata
def test_reference_pose() -> None:
    """核对躯干里的心室表面。心尖相对主动脉瓣应朝病人左前下方。"""
    data = json.loads(TARGET.read_text())
    heart = load_heart(Path("runs/hearts/average.npz"))
    rotation, offset, _ = position(
        heart, load_torso(Path("data"), 0), alignment(heart, heart), Pose()
    )
    nodes = heart.nodes @ rotation.T + offset
    surface = np.array(data["positions"])
    indices = np.array(data["nodes"])
    np.testing.assert_array_equal(KDTree(nodes).query(surface)[1], indices)
    z = heart.coords.z[indices]
    apex = surface[(z >= 0) & (z < 0.05)].mean(axis=0)
    valve = np.mean(data["valves"][0]["ring"], axis=0)
    left, back, up = apex - valve
    assert left > 0 and back < 0 and up < 0


@pytest.mark.realdata
def test_reference_heart() -> None:
    """核对表面、瓣膜和部位名称，包含所有十五个部位。"""
    expected = json.loads(TARGET.read_text())
    page = Path("src/percuss/viewer/report.html").read_text()
    assert TARGET.read_text() in page
    assert 4900 <= len(expected["triangles"]) // 3 <= 5100
    assert len(expected["valves"]) == 4
    assert set(expected["labels"]) == set(range(len(NAMES)))
    assert expected["names"] == CHINESE
    assert list(expected["names"]) == list(NAMES)
    assert "cases" not in expected
    assert generate() == expected
