"""用自动生成的心肌块和球面检查传播图、有限元、两种导联场和信号合成。"""

from dataclasses import replace
from itertools import permutations

import numpy as np
from scipy.spatial import KDTree

from percuss.anatomy.heart import Coordinates, Heart, neighbours, stiffness
from percuss.anatomy.patient import Patient
from percuss.physics.activation import Activation, Tissue, earliest
from percuss.physics.ecg import ecg
from percuss.physics.leadfield import BoundaryField
from percuss.physics.volume import volume_field
from study.physics import morphology, relative, rotation_error, sphere, sphere_error


def miniature(shape: tuple[int, int, int] = (5, 9, 11), spacing: float = 1.0) -> Heart:
    """用立方格的六种轴排列铺满四面体，两侧表面模拟两片心内膜。"""
    nodes = np.indices(shape).reshape(3, -1).T.astype(float)
    x, y, z = nodes.T.copy()
    span = tuple(size - 1 for size in shape)
    cubes = np.indices(span).reshape(3, -1).T
    cells = []
    for order in permutations(range(3)):
        path = np.vstack(
            (
                np.zeros(3, dtype=int),
                np.cumsum(np.eye(3, dtype=int)[list(order)], axis=0),
            )
        )
        corners = cubes[:, None, :] + path
        cells.append(np.ravel_multi_index(corners.transpose(2, 0, 1), shape))
    mesh = np.concatenate(cells)
    nodes -= nodes.mean(axis=0)
    nodes *= spacing
    fibers = np.tile([0.0, 0.0, 1.0], (len(nodes), 1))
    transfer = stiffness(nodes, mesh, np.tile([0.0, 0.0, 1.0], (len(mesh), 1)), nodes)
    depth = np.minimum(x, span[0] - x)
    coords = Coordinates(
        z / span[2], y / span[1] * 2 * np.pi - np.pi, depth * 2 / span[0]
    )
    right = x < span[0] / 2
    return Heart(
        nodes,
        neighbours(nodes, nodes),
        fibers,
        coords,
        right,
        np.where(right, 14, 13),
        np.full(len(x), 30.0),
        depth * spacing,
        np.zeros((5, 3)),
        nodes,
        transfer,
        ~right | (y < span[1] / 2),
    )


def test_pacing_and_blocks() -> None:
    """在自动生成的双面心肌和球形躯干上执行正式的起搏和束支阻滞检查。"""
    h = miniature((15, 7, 21), spacing=2)
    x, y, z = h.nodes.T
    # 顶端两侧分别为右室流出道和左冠窦，右侧沿前后分成六段。
    labels = h.site.copy()
    outlet = (x <= -10) & (z >= 16)
    labels[outlet] = 6 + np.minimum((y[outlet] + 6) // 2, 5).astype(int)
    labels[(x >= 10) & (z >= 16)] = 0
    h = replace(h, site=labels)
    body = sphere(80, 2)
    # 肢体电极放在两肩和下端。平板的两片内膜与 x 轴垂直，V1 和 V6 分别正对两片内膜。
    targets = np.array(
        [
            [-45, 0, 65],
            [45, 0, 65],
            [0, 0, -80],
            [-80, 0, 0],
            [-30, -70, 0],
            [0, -80, 0],
            [30, -70, 0],
            [55, -55, 0],
            [80, 0, 0],
        ]
    )
    electrodes = body.centers[KDTree(body.centers).query(targets)[1]]
    field = BoundaryField.solve(body).direct(electrodes, h.fine)
    scores = morphology(Patient(h, (h.transfer.T @ field.T).T, Tissue(), {}))
    assert scores["rv_down"] >= 0.9 * 24 and scores["rv_up"] >= 0.9 * 24, scores
    assert scores["lcc"] and scores["apex"], scores
    assert scores["left"] and scores["right"], scores


def test_surface_layers() -> None:
    """薄室间隔可在心肌内传导，两个不相接的内膜面之间不能有快速直连。"""
    h = miniature()
    h = replace(
        h,
        coords=replace(h.coords, rho=np.ones(len(h.nodes))),
        valve_distance=np.zeros(len(h.nodes)),
    )
    np.testing.assert_array_equal(h.fast, h.cavity_distance < 2)
    assert np.any(h.fast & h.mesh_left & h.right)
    assert np.any(h.fast & h.mesh_left & ~h.right)
    assert np.any(h.fast & (h.coords.z >= 0.85))
    activation = Activation(h, Tissue())
    n = len(h.nodes)
    i, j = activation.graph[n:, n:].nonzero()
    assert len(i) > 0
    assert not np.any(h.right[i] != h.right[j])
    i, j = activation.graph[:n, :n].nonzero()
    assert np.any(h.right[i] != h.right[j])
    up = activation.graph[:n, n:].diagonal()
    down = activation.graph[n:, :n].diagonal()
    assert np.array_equal(up > 0, h.fast)
    np.testing.assert_allclose(up[up > 0], 20)
    np.testing.assert_allclose(down[h.fast], 2)


def test_five_origins() -> None:
    """用原网格标签区分右室游离壁和间隔，逐处检查距离、高度、最近节点和时序。"""
    h = miniature()
    h = replace(
        h,
        coords=replace(h.coords, rho=np.zeros(len(h.nodes))),
        valve_distance=np.where(h.coords.z == 0.7, 20.0, 30.0),
    )
    graph = Activation(h, Tissue())
    zones = graph.origins()
    left = ~h.right
    free = h.right & ~h.mesh_left
    septum = h.right & h.mesh_left
    expected = [
        (left, 1.8, 0.8, 0),
        (left, 0.6, 0.8, 10),
        (left, -1.8, 0.8, 8),
        (free, 0.6, 0.8, 6),
        (septum, 0.0, 0.5, 9),
    ]
    assert len(zones) == 5
    for (zone, offset), (mask, phi, z, delay) in zip(zones, expected, strict=True):
        allowed = mask & h.fast & (h.valve_distance > 20) & (h.coords.z < 0.8)
        assert len(np.unique(zone)) == 12 and allowed[zone].all()
        arc = np.abs((h.coords.phi - phi + np.pi) % (2 * np.pi) - np.pi)
        distance = 0.6 * arc + abs(h.coords.z - z)
        np.testing.assert_allclose(
            np.sort(distance[zone]), np.sort(distance[allowed])[:12]
        )
        assert offset == delay
    assert graph.branches().shape == (5, len(h.nodes))


def test_no_shortcut() -> None:
    """相距不到五毫米而中间没有心肌的两片流出道不能直接相连。"""
    surface = np.indices((1, 4, 4)).reshape(3, -1).T.astype(float)
    nodes = np.vstack((surface, surface + [4, 0, 0]))
    a, b = neighbours(nodes, nodes).T
    assert len(a) and np.all(nodes[a, 0] == nodes[b, 0])


def test_entry_anywhere() -> None:
    """最高处内膜的早搏等一次延迟就能进入快速层，加上高度上限以后要绕到下方才行。"""
    h = miniature()
    top = np.flatnonzero((h.cavity_distance == 0) & (h.coords.z == 1))[:1]
    free = Activation(h, Tissue())
    capped = Activation(h, Tissue(entry=0.5))
    # 每个快速层节点都有一条从心肌进入的边，设上限时只留下方的。
    layer = np.flatnonzero(free.layer)
    inward = np.asarray(free.graph[layer, layer + free.n]).ravel()
    np.testing.assert_array_equal(inward, Tissue().delay)
    lower = layer[h.coords.z[layer] < 0.5]
    limited = np.asarray(capped.graph[layer, layer + capped.n]).ravel()
    assert np.count_nonzero(limited) == len(lower) < len(layer)
    assert (free.pace(top) <= capped.pace(top)).all()


def test_activation() -> None:
    """确认全部节点可达、横向传播较慢、阻滞后最早到达时间按剩余起点重算。"""
    h = miniature()
    graph = Activation(h, Tissue())
    tree = KDTree(h.nodes)
    src, along, across = np.asarray(tree.query([[0, 0, 0], [0, 0, 3], [0, 3, 0]])[1])
    times = graph.pace(np.array([src]))[0]
    assert np.isfinite(times).all()
    np.testing.assert_allclose(times[[along, across]], [3 / 0.75, 3 / 0.315])
    branches = graph.branches()
    assert np.all(branches.min(axis=0) <= branches[3:].min(axis=0))
    assert np.all(branches.min(axis=0) <= branches[:3].min(axis=0))
    assert np.isfinite(earliest(branches)).all()


def test_sphere_and_rotation() -> None:
    """在小心脏上核对解析解、刚体旋转和肢体导联恒等式。"""
    assert sphere_error() < 0.01
    h = miniature()
    body = sphere(40, 2)
    assert rotation_error(h, body) < 0.01
    lead = BoundaryField.solve(body).direct(body.electrodes, h.fine)
    weights = (h.transfer.T @ lead.T).T
    np.testing.assert_allclose(weights.sum(axis=1), 0, atol=1e-10)
    raw = ecg(weights, Activation(h, Tissue()).pace(np.array([0]))[0], 0.25)
    np.testing.assert_allclose(raw[1], raw[0] + raw[2], atol=1e-12)


def test_volume() -> None:
    """在 CPU 上用三维有限体积和边界元分别预测小心脏的电位。"""
    import torch

    torch.set_num_threads(1)
    h = miniature()
    body = sphere(40, 3)
    exact = BoundaryField.solve(body).direct(body.electrodes, h.fine)
    volume = volume_field(body, h.fine, 2.0, device="cpu")
    at = Activation(h, Tissue()).pace(np.array([0]))[0]

    def waveform(lead: np.ndarray) -> np.ndarray:
        """两种独立电位场使用同一次激动。"""
        return ecg((h.transfer.T @ lead.T).T, at, 0.25)

    assert relative(waveform(volume), waveform(exact)) <= 0.10
