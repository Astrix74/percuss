"""固定姿势、电极或传导，比较同一人同一起点的右侧早搏。checks cause --part factors 把配对波形存入 runs/cause/recomputed/factors/。"""

from dataclasses import replace

import numpy as np

from checks.cause.cases import Case, Paths
from percuss.physics.activation import Activation, Tissue
from percuss.physics.ecg import ecg
from percuss.run import save
from percuss.signal.prepare import prepare
from percuss.simulate.patient import Pose

CONDUCTION = (
    "baseline",
    "typical",
    "unrestricted",
    "no_outflow",
    "faster_muscle",
    "endocardial",
)
PLACEMENT = ("baseline", "angles", "position", "electrodes", "all")


def activations(case: Case) -> list[np.ndarray]:
    """前五组用同一批起点，最后一组在距内膜三毫米以内重新取点。"""
    heart, tissue = case.heart, case.tissue
    open_layer = replace(tissue, entry=2.0)
    cut = replace(
        heart,
        cavity_distance=np.where(
            heart.valve_distance <= 20, np.inf, heart.cavity_distance
        ),
    )
    baseline = Activation(heart, tissue).pace(np.r_[case.right, case.inner])
    normal, inner = np.split(baseline, 2)
    return [
        normal,
        Activation(heart, replace(Tissue(), slope=tissue.slope)).pace(case.right),
        Activation(heart, open_layer).pace(case.right),
        Activation(cut, open_layer).pace(case.right),
        Activation(heart, replace(tissue, speed=1.3 * tissue.speed)).pace(case.right),
        inner,
    ]


def simulate(case: Case, paths: Paths) -> np.ndarray:
    """六种传导与起点设置分别配五套导联场，摆放改变时无需重算激动。"""
    pose, typical = case.pose, Pose()
    placements = [
        (pose, case.electrodes),
        (replace(pose, x=typical.x, y=typical.y, z=typical.z), case.electrodes),
        (
            replace(pose, left=typical.left, up=typical.up, gap=typical.gap),
            case.electrodes,
        ),
        (pose, case.torso.electrodes),
        (typical, case.torso.electrodes),
    ]
    grid = paths.grid(case.torso, case.number // 3)
    fields = [case.weights(grid, p, e) for p, e in placements]
    waves = np.empty(
        (len(CONDUCTION), len(PLACEMENT), len(case.right), 8, 40), np.float32
    )
    for row, times in enumerate(activations(case)):
        for column, weights in enumerate(fields):
            for beat, time in enumerate(times):
                waves[row, column, beat] = prepare(
                    ecg(weights, time, case.tissue.slope)
                ).signal
    return waves


def compute(paths: Paths, number: int) -> None:
    """每位虚拟病人写一份，保存分组供核对与配对重抽。"""
    path = paths.root / f"factors/{number}.npz"
    if not path.exists():
        case = Case.draw(paths, number)
        save(
            path,
            wave=simulate(case, paths),
            site=case.heart.site[case.right],
            heart=np.array(number % 20 + 1),
        )
