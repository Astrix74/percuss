"""在平均心脏和平均躯干上独立重算教学页的起点、心电图和模型输入。"""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from checks.explore import ATLAS
from checks.reference import TARGET
from percuss.anatomy.heart import alignment, load_heart
from percuss.anatomy.sites import patches
from percuss.anatomy.torso import load_torso
from percuss.audit.worlds import arrival, changes, moved, raised
from percuss.infer.bundle import MODEL, verify
from percuss.infer.locate import locate
from percuss.physics.activation import Tissue
from percuss.physics.ecg import ecg
from percuss.physics.leadfield import Grid, cached_boundary
from percuss.signal.prepare import INDEPENDENT, prepare
from percuss.simulate.patient import Pose, position
from percuss.viewer.prediction import sites

pytestmark = pytest.mark.realdata


def test_explore_sources(exploration: dict) -> None:
    """每块在可选范围里先取中心，再逐个用两两距离独立核对最远点。"""
    heart = load_heart(Path("runs/hearts/average.npz"))
    xyz = (heart.nodes - heart.marks[0]) @ alignment(heart, heart).T
    with np.load(ATLAS) as z:
        centers = z["centers"]
    labels = patches(xyz, heart.site, centers)
    allowed = (
        (heart.site < 13) | (heart.cavity_distance < 4) | (heart.coords.rho > 0.75)
    )
    origins = exploration["origins"]
    for k, center in enumerate(centers):
        nodes = np.flatnonzero((labels == k) & allowed)
        chosen = [o["node"] for o in origins[4 * k : 4 * k + 4]]
        assert chosen[0] == nodes[cdist(xyz[nodes], center[None]).argmin()]
        for i in range(1, 4):
            nearest = cdist(xyz[nodes], xyz[chosen[:i]]).min(axis=1)
            assert chosen[i] == nodes[nearest.argmax()]
    for o in origins:
        assert o["inner"] == (heart.coords.rho[o["node"]] < 0.5)


def test_explore_physics(exploration: dict) -> None:
    """重算所有起点的激动和波形，再抽取二十个起点逐条件重算模型答案。"""
    verify()
    heart = load_heart(Path("runs/hearts/average.npz"))
    torso = load_torso(Path("data"), 0)
    grid = Grid(cached_boundary(torso, Path("runs/fields/0.npz")))
    nodes = json.loads(TARGET.read_text())["nodes"]
    sources = np.array([o["node"] for o in exploration["origins"]])
    original = np.array([o["origin"] for o in exploration["origins"]])
    selected = set(np.linspace(0, 191, 20, dtype=int))
    tissue = Tissue()
    ordinary = arrival(heart, tissue, sources, None, frozenset())
    for world in exploration["worlds"]:
        flags = changes(world["name"], 0)
        at = (
            arrival(heart, tissue, sources, None, flags)
            if "slow" in flags
            else ordinary
        )
        expected = exploration["times"][world["timing"]]
        np.testing.assert_array_equal(expected, np.rint(at[:-1, nodes]))
        rot, shift, _ = position(
            heart, torso, alignment(heart, heart), moved(Pose(), flags)
        )
        transform = np.array(world["pose"]).reshape(3, 4)
        np.testing.assert_allclose(
            original @ transform[:, :3].T + transform[:, 3],
            heart.nodes[sources] @ rot.T + shift,
            rtol=0,
            atol=2e-6,
        )
        electrodes = (
            raised(torso, torso.electrodes, 25) if "v25" in flags else torso.electrodes
        )
        weights = (
            heart.transfer.T @ grid.potential(electrodes, heart.fine @ rot.T + shift).T
        ).T
        sinus = prepare(ecg(weights, at[-1], tissue.slope), "sinus")
        for i, activation in enumerate(at[:-1]):
            raw = ecg(weights, activation, tissue.slope)
            original_wave = raw[INDEPENDENT, 38::2].astype(float)
            peak = np.abs(original_wave).max()
            step = peak / 32767
            assert world["answers"][i]["step"] == pytest.approx(step, rel=1e-6, abs=0)
            np.testing.assert_allclose(
                world["waves"][i], original_wave, atol=step / 2 + 1e-6 * peak, rtol=0
            )
            if i in selected:
                answer = locate(MODEL, prepare(raw), sinus)
                expected_answer = world["answers"][i]
                assert expected_answer["left"] == pytest.approx(answer.left, abs=1e-6)
                assert expected_answer["reason"] == answer.abstain
                rows, _ = sites(answer)
                ordered = sorted(
                    (r for r in rows if r["candidate"]), key=lambda r: -r["conditional"]
                )
                assert expected_answer["list"] == [r["name"] for r in ordered]
