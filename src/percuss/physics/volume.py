"""用独立的三维有限体积法核对边界元，不使用任何边界元系数。"""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import KDTree

from percuss.anatomy.torso import Torso


def voxelize(torso: Torso, step: float) -> tuple[np.ndarray, np.ndarray]:
    """沿 z 方向发射射线，用三角形交点奇偶性识别体内立方体。"""
    # 避免规则网格的射线恰好穿过相邻三角形的公共顶点，导致一次出入被重复计数。
    origin = torso.vertices.min(axis=0) - step + step * 1e-6 * np.sqrt([2.0, 3.0, 5.0])
    vertices = (torso.vertices - origin) / step
    shape = tuple(np.ceil(vertices.max(axis=0)).astype(int) + 2)
    crossings = np.zeros(shape, dtype=np.uint8)
    for triangle in vertices[torso.faces]:
        a, b, c = triangle
        matrix = np.stack((b - a, c - a), axis=1)
        if abs(np.linalg.det(matrix[:2])) < 1e-10:
            continue
        lo = np.ceil(triangle[:, :2].min(axis=0)).astype(int)
        hi = np.floor(triangle[:, :2].max(axis=0)).astype(int)
        if np.any(lo > hi):
            continue
        xy = np.indices(tuple(hi - lo + 1)).reshape(2, -1) + lo[:, None]
        uv = np.linalg.inv(matrix[:2]) @ (xy - a[:2, None])
        mask = (uv >= 0).all(axis=0) & (uv.sum(axis=0) <= 1)
        i, j = xy[:, mask]
        k = np.ceil(a[2] + matrix[2] @ uv[:, mask]).astype(int)
        crossings[i, j, k] += 1
    return origin, (np.cumsum(crossings, axis=2, dtype=np.uint8) % 2).astype(bool)


def solve_volume(
    body: np.ndarray,
    origin: np.ndarray,
    step: float,
    electrodes: np.ndarray,
    device: str | None = None,
) -> np.ndarray:
    """由欧姆定律和各体素的电流守恒建立六邻接系统，用对角预条件共轭梯度求解。"""
    import torch

    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    # 每个内表面的电导等于电导率乘面积再除以边长。以第一个电极作共同回流端。
    voxels = np.argwhere(body)
    nearest = KDTree(voxels, leafsize=16).query((electrodes - origin) / step)[1]
    indices = voxels[nearest]
    rhs = np.zeros((len(electrodes) - 1, *body.shape), dtype=np.float32)
    rhs[(slice(None), *indices[0])] = -1
    rhs[(np.arange(len(rhs)), *indices[1:].T)] += 1
    faces = []
    diagonal = np.zeros(body.shape, dtype=np.float32)
    for axis in range(3):
        low = [slice(None)] * 3
        high = low.copy()
        low[axis] = slice(None, -1)
        high[axis] = slice(1, None)
        edge = (body[tuple(low)] & body[tuple(high)]).astype(np.float32)
        diagonal[tuple(low)] += edge
        diagonal[tuple(high)] += edge
        faces.append(torch.as_tensor(edge, device=device))
    inv = torch.as_tensor(1 / np.maximum(diagonal, 1), device=device)
    residual = torch.as_tensor(rhs, device=device)
    potential = torch.zeros_like(residual)

    def dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """每个注入点独立归约，避免不同右端项相互影响。"""
        return (x * y).sum((1, 2, 3), keepdim=True)

    def flux(x: torch.Tensor) -> torch.Tensor:
        """相邻两个体素的电流成对抵消，体外绝缘。"""
        out = torch.zeros_like(x)
        for axis, face in enumerate(faces, 1):
            size = x.shape[axis] - 1
            current = (x.narrow(axis, 1, size) - x.narrow(axis, 0, size)) * face
            out.narrow(axis, 1, size).add_(current)
            out.narrow(axis, 0, size).sub_(current)
        return out

    direction = inv * residual
    energy = dot(residual, direction)
    for iteration in range(2500):
        applied = flux(direction)
        alpha = energy / dot(direction, applied).clamp_min(1e-25)
        potential.add_(direction * alpha)
        residual.sub_(applied * alpha)
        scaled = inv * residual
        updated = dot(residual, scaled)
        direction = scaled + (updated / energy.clamp_min(1e-25)) * direction
        energy = updated
        if iteration % 25 == 24 and float(dot(residual, residual).max()) < 2e-10:
            break
    else:
        raise ArithmeticError("三维有限体积求解未收敛")
    values = potential.cpu().numpy() / (0.2 * step * 1e-3)
    return np.concatenate((np.zeros_like(values[:1]), values))


def volume_field(
    torso: Torso, points: np.ndarray, step: float = 4.0, device: str | None = None
) -> np.ndarray:
    """用四毫米立方体求体积场，再插值到细心肌节点。"""
    origin, body = voxelize(torso, step)
    volume = solve_volume(body, origin, step, torso.electrodes, device)
    locations = ((points - origin) / step).T
    return np.stack([map_coordinates(field, locations, order=3) for field in volume])
