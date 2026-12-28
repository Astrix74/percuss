"""重新计算平均心脏，逐顶点、逐导联核对内嵌的参考数据。"""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import KDTree

from checks.reference import TARGET, generate
from percuss.anatomy.heart import alignment, load_heart
from percuss.anatomy.sites import NAMES
from percuss.anatomy.torso import load_torso
from percuss.physics.activation import Activation, Tissue
from percuss.simulate.patient import Pose, position


@pytest.mark.realdata
def test_reference_pose() -> None:
    """核对躯干里的起点和心室表面。心尖相对主动脉瓣应朝病人左前下方。"""
    data = json.loads(TARGET.read_text())
    heart = load_heart(Path("runs/hearts/average.npz"))
    rotation, offset, _ = position(
        heart, load_torso(Path("data"), 0), alignment(heart, heart), Pose()
    )
    nodes = heart.nodes @ rotation.T + offset
    origins = [case["node"] for case in data["cases"]]
    np.testing.assert_allclose(
        [case["origin"] for case in data["cases"]], nodes[origins], atol=0.00051, rtol=0
    )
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
