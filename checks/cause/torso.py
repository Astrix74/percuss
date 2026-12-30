"""只换躯干电导率，比较均匀组织和同时加入肺与血液。checks cause --part torso 保存两种网格的波形到 runs/cause/recomputed/torso/。"""

from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import map_coordinates
from scipy.spatial import KDTree

from checks.cause.cases import Case, Paths
from checks.cause.chest import blood_fraction, fit_lungs
from percuss.physics.activation import Activation
from percuss.physics.volume import voxelize
from percuss.run import save


def conductance(relative: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """相邻体素各有半格串联，面电导取调和平均，体表不通电。"""
    faces = []
    diagonal = np.zeros(relative.shape, np.float32)
    for axis in range(3):
        first = [slice(None)] * 3
        second = first.copy()
        first[axis] = slice(None, -1)
        second[axis] = slice(1, None)
        left, right = relative[tuple(first)], relative[tuple(second)]
        face = np.where(
            (left > 0) & (right > 0),
            2 * left * right / np.maximum(left + right, 1e-9),
            0,
        ).astype(np.float32)
        diagonal[tuple(first)] += face
        diagonal[tuple(second)] += face
        faces.append(face)
    return faces, np.where(diagonal > 0, 1 / np.maximum(diagonal, 1e-9), 0).astype(
        np.float32
    )


def solve(
    relative: np.ndarray, origin: np.ndarray, step: float, electrodes: np.ndarray
) -> tuple[np.ndarray, int]:
    """沿用体积法的六邻接通量和残差标准，非均匀介质改用逐面电导。"""
    if not torch.backends.mps.is_available():
        raise RuntimeError("肺和血液对照需启用 Apple GPU。")
    voxels = np.argwhere(relative > 0)
    indices = voxels[KDTree(voxels).query((electrodes - origin) / step)[1]]
    rhs = np.zeros((len(electrodes) - 1, *relative.shape), np.float32)
    rhs[(slice(None), *indices[0])] = -1
    rhs[(np.arange(len(rhs)), *indices[1:].T)] += 1
    faces, inverse = conductance(relative)
    edges = [torch.as_tensor(face, device="mps") for face in faces]
    scale = torch.as_tensor(inverse, device="mps")
    residual = torch.as_tensor(rhs, device="mps")
    voltage = torch.zeros_like(residual)

    def flux(field: torch.Tensor) -> torch.Tensor:
        """每个面流出的电流等于相邻体素流入的电流。"""
        total = torch.zeros_like(field)
        for axis, edge in enumerate(edges, 1):
            length = field.shape[axis] - 1
            current = (
                field.narrow(axis, 1, length) - field.narrow(axis, 0, length)
            ) * edge
            total.narrow(axis, 1, length).add_(current)
            total.narrow(axis, 0, length).sub_(current)
        return total

    def dot(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        """按电极独立归约。"""
        return (first * second).sum((1, 2, 3), keepdim=True)

    direction = scale * residual
    energy = dot(residual, direction)
    for iteration in range(6000):
        flow = flux(direction)
        length = energy / dot(direction, flow).clamp_min(1e-25)
        voltage.add_(direction * length)
        residual.sub_(flow * length)
        scaled = scale * residual
        updated = dot(residual, scaled)
        direction = scaled + (updated / energy.clamp_min(1e-25)) * direction
        energy = updated
        if iteration % 25 == 24 and float(dot(residual, residual).max()) < 2e-10:
            values = voltage.cpu().numpy() / (0.2 * step * 1e-3)
            return np.concatenate((np.zeros_like(values[:1]), values)), iteration
    raise ArithmeticError("躯干电位在六千次迭代内未收敛。")


def simulate(case: Case, folder: Path, step: float) -> dict[str, np.ndarray]:
    """对同一人的两套导联场复用激动时间，四毫米和两毫米网格复用肺形。"""
    nodes, fine = case.placed(case.pose)
    origin, body = voxelize(case.torso, step)
    with np.load(folder / f"lung-{case.number % 10}.npz") as source:
        base, lung = fit_lungs(case.torso, nodes, source["points"].astype(float))
    blood = blood_fraction(case.heart, nodes, fine, origin, body.shape, step)
    nearest = np.round((np.argwhere(body) * step + origin - base) / 4).astype(int)
    inside = lung[tuple(np.clip(nearest, 0, np.array(lung.shape) - 1).T)]
    mixed = body.astype(float)
    mixed[body] = np.where(inside, 0.05 / 0.2, 1 + (0.7 / 0.2 - 1) * blood[body])
    times = case.times(Activation(case.heart, case.tissue))
    beats = []
    info = [lung.sum() * 0.064, blood.sum() * step**3 / 1000]
    for relative in (body.astype(float), mixed):
        field, iteration = solve(relative, origin, step, case.electrodes)
        potentials = np.stack(
            [map_coordinates(v, ((fine - origin) / step).T, order=3) for v in field]
        )
        beats.append(case.waves((case.heart.transfer.T @ potentials.T).T, *times))
        info.append(iteration)
    wave, sinus = zip(*beats, strict=True)
    return {
        "wave": np.stack(wave),
        "sinus": np.stack(sinus),
        "site": case.sites,
        "info": np.array(info),
    }


def compute(paths: Paths, number: int, step: int = 4) -> None:
    """逐人保存模拟结果，细网格单独保存，中断后只补未完成者。"""
    folder = paths.root / "torso"
    dest = folder / f"{step}mm-{number}.npz"
    if not dest.exists():
        save(dest, **simulate(Case.draw(paths, number), folder, step))
