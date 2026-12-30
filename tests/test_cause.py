"""用手算例核对部位配平、方差归因和快速层规则。uv run pytest tests/test_cause.py 在终端报告结果，无需真人或网格文件。"""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from checks.__main__ import parser
from checks.cause.anova import decompose
from checks.cause.cases import Paths
from checks.cause.fast_layer import width_sd
from checks.cause.paired import resampled
from checks.cause.rules import RULES, Propagation, muscle, regions, speeds
from checks.cause.run import tasks
from checks.cause.stats import balance, spread
from checks.cause.torso import conductance
from percuss.anatomy.heart import Heart
from percuss.physics.activation import Activation, Tissue


def test_site_weights() -> None:
    """两部位总权重各半，第一组内部按一比三分配，第四行不属于目标人群。"""
    labels = np.array([1, 1, 2, 3])
    sites = np.array([1, 2])
    shares = np.array([0.5, 0.5])
    weights = np.array([1, 3, 10, 100])
    np.testing.assert_allclose(
        balance(labels, sites, shares, weights), [0.125, 0.375, 0.5, 0]
    )
    # 两组均值为三和七，整体为五，组间方差为四，组内方差为三的一半。
    outcome = np.array([[0], [4], [7], [99]])
    result = spread(outcome, labels, sites, shares, weights)
    np.testing.assert_allclose(result.mean, [5])
    np.testing.assert_allclose(result.between, [4])
    np.testing.assert_allclose(result.within, [1.5])
    with pytest.raises(ValueError, match="缺少"):
        balance(labels, sites, shares, np.array([1, 3, 0, 100]))


def test_resample_people() -> None:
    """每人有两个部位，值相差四。若只抽中第一人，组内方差为零，两人各抽一次则多出一。"""
    values = np.zeros((2, 2, 1, 8, 40))
    values[:, :, 0, 3, 0] = [[1, 5], [3, 7]]
    actual = resampled(values, np.array([0.5, 0.5]), np.array([[0, 0], [0, 1]]))
    np.testing.assert_allclose(actual, [[4, 4, 4], [5, 4, 5]])


def test_variance_contribution() -> None:
    """训练集截距和斜率都为 2/5，缺一项时只剩截距。贡献是留出误差之差。"""
    groups = {"position": np.array([[-1], [1], [-1], [1]])}
    train = np.array([True, True, False, False])
    result = decompose(groups, np.array([0, 2, 0, 2]), train)
    assert result == pytest.approx(
        {"total": 1, "residual": 0.72, "explained": 0.28, "position": 0.64}
    )
    # 只改留出答案，系数应保持不变，预测仍为零和五分之四。
    changed = decompose(groups, np.array([0, 2, 0, 0.8]), train)
    assert changed["residual"] == pytest.approx(0)


def miniature() -> Heart:
    """依次放左室低点、限高边界、间隔右面、外壁远近点、低位瓣周点和深部心肌。"""
    return cast(
        Heart,
        SimpleNamespace(
            nodes=np.array(
                [
                    [0, 0, 0],
                    [1, 0, 0],
                    [0, 1, 0],
                    [0, 2, 0],
                    [0, 3, 0],
                    [1, 3, 0],
                    [0, 4, 0],
                ],
                float,
            ),
            edges=np.array([[0, 1], [2, 3], [3, 4], [4, 5], [4, 6]]),
            fibers=np.tile([1.0, 0.0, 0.0], (7, 1)),
            fast=np.array([1, 1, 1, 1, 1, 1, 0], bool),
            right=np.array([0, 0, 1, 1, 1, 1, 1], bool),
            mesh_left=np.array([1, 1, 1, 0, 0, 0, 0], bool),
            valve_distance=np.array([10, 10, 30, 21, 20, 19, 40]),
            coords=SimpleNamespace(
                z=np.array([0.3, 0.5, 0.8, 0.8, 0.8, 0.4, 0.2]),
                phi=np.array([0, np.pi, np.pi, 0.1, 0.8, 1.0, 0]),
            ),
        ),
    )


def test_entry_regions() -> None:
    """限高不含边界，瓣周含二十毫米。只有 D 连低处的瓣周快速层一起去掉。"""
    allowed = {
        "A": [0, 5],
        "B": [0, 1, 2, 3, 4, 5],
        "C": [0, 3, 4, 5],
        "C′": [0, 3, 5],
        "D": [0, 3],
        "E": [0, 1, 2, 3, 4, 5],
        "F": [0, 1, 2, 3, 4, 5],
    }
    assert [rule.name for rule in RULES] == list(allowed)
    for rule in RULES:
        layer, entry = regions(miniature(), Tissue(), rule)
        np.testing.assert_array_equal(
            np.flatnonzero(layer), range(4 if rule.name == "D" else 6)
        )
        np.testing.assert_array_equal(np.flatnonzero(entry), allowed[rule.name])


def test_variable_speed() -> None:
    """原速度在区间中点，减慢与疏密两种规则都应保留这个分位。"""
    heart = miniature()
    values = {rule.name: speeds(heart, Tissue(), rule) for rule in RULES}
    np.testing.assert_allclose(values["A"], 1.5)
    np.testing.assert_allclose(values["E"], 1.1)
    np.testing.assert_allclose(values["F"], [1.45, 1.45, 1.1, 1.45, 1.1, 1.1, 1.45])


def test_voxel_faces() -> None:
    """导电率为一和三的相邻两格串联，面电导为一点五，第三格体外不导电。"""
    faces, inverse = conductance(np.array([1.0, 3.0, 0.0]).reshape(3, 1, 1))
    np.testing.assert_allclose(faces[0].ravel(), [1.5, 0])
    np.testing.assert_allclose(inverse.ravel(), [2 / 3, 2 / 3, 0])


def test_cause_options() -> None:
    """单项命令有明确的进程和项目范围。"""
    root = parser()
    args = root.parse_args(["cause", "--part", "regions"])
    assert args.part == "regions" and args.jobs == 3
    for option in (["--jobs", "4"], ["--part", "unknown"]):
        with pytest.raises(SystemExit):
            root.parse_args(["cause", *option])


def test_propagation() -> None:
    """定稿的图逐项等同正式传播图。D 只把两个端点都在瓣周浅层的边改快，F 的跨区边各走半程。"""
    heart = miniature()
    rules = {rule.name: rule for rule in RULES}
    tissue = Tissue()
    expected = Activation(heart, tissue).graph.toarray()
    np.testing.assert_array_equal(
        Propagation(heart, tissue, rules["A"]).graph.toarray(), expected
    )
    shallow = muscle(heart, tissue, rules["D"])
    assert shallow[3] == pytest.approx(1 / 0.98)
    assert shallow[2] == pytest.approx(1 / (0.75 * 0.42))
    graph = Propagation(heart, tissue, rules["F"]).graph
    assert graph[10, 11] == pytest.approx(0.5 / 1.45 + 0.5 / 1.1)


def test_resume(tmp_path: Path) -> None:
    """两种体积网格共用一项显卡任务，已完成的人群与起搏任务不会重复分派。"""
    paths = Paths(tmp_path, tmp_path)
    parts = {"factors", "regions", "torso"}
    assert len(list(tasks(paths, parts))) == 78 + 78 + 20 + 27 + 1
    (paths.root / "regions").mkdir(parents=True)
    for file in ("people-7.npz", "pace-2.npz"):
        (paths.root / "regions" / file).touch()
    assert len(list(tasks(paths, parts))) == 78 + 77 + 19 + 27 + 1
    assert not list(tasks(paths, {"spread", "learning", "anova", "population"}))


def test_width_sd() -> None:
    """两组宽度相差四，按一比三配平时组间方差为三。每人所有部位同加两毫秒，额外增加一。"""
    values = np.array([[[90.0], [94.0]], [[92.0], [96.0]]])
    shares = np.array([0.25, 0.75])
    assert width_sd(values, shares) == pytest.approx(2)
    draws = values[np.array([[0, 0], [0, 1]])]
    np.testing.assert_allclose(width_sd(draws, shares), [np.sqrt(3), 2])
