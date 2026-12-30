"""生成本地逐例分拍核查图和模拟、真人中位波形对照。

由 uv run python -m checks physics 调用，在 runs/beats/ 和物理检查目录生成图片。
"""

import os
from pathlib import Path

import numpy as np

from percuss.data.pilot import pilot_ids
from percuss.signal.prepare import INDEPENDENT, LEADS


def traces(sim: list[np.ndarray], real: list[np.ndarray], path: Path) -> None:
    """每行一种节律，八列共用同一幅度标尺，彩色线是两组中位数。"""
    os.environ.setdefault("MPLCONFIGDIR", str(path.parents[2] / "cache/mpl"))
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        3, 8, figsize=(15, 6), sharex=True, sharey=True, layout="constrained"
    )
    for row, (sim_group, real_group) in enumerate(zip(sim, real)):
        for col, lead in enumerate(INDEPENDENT):
            ax = axes[row, col]
            for group, color, name in (
                (real_group, "#14605e", "Pilot"),
                (sim_group, "#c85726", "Simulation"),
            ):
                ax.plot(
                    np.arange(40) * 5 - 90,
                    np.median(group[:, col], axis=0),
                    color=color,
                    label=name,
                )
            if row == 0:
                ax.set_title(LEADS[lead])
            if col == 0:
                ax.set_ylabel(("RVOT", "LVOT", "Sinus")[row])
            ax.grid(alpha=0.16)
    axes[0, 0].legend(fontsize=7)
    fig.supxlabel("ms")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def sheets(runs: Path) -> None:
    """每人一格展示 II、V1、V5，灰色为其他类，红色为早搏，蓝色为正常心跳。"""
    os.environ.setdefault("MPLCONFIGDIR", str(runs / "cache/mpl"))
    import matplotlib.pyplot as plt

    for page in range(len(pilot_ids()) // 28):
        dest = runs / "beats" / f"sheet-{page + 1}.png"
        if dest.exists() and all(
            dest.stat().st_mtime_ns
            > (runs / "beats" / f"{i:02}.npz").stat().st_mtime_ns
            for i in range(page * 28, (page + 1) * 28)
        ):
            continue
        fig, axes = plt.subplots(7, 4, figsize=(16, 16), layout="constrained")
        for index, ax in enumerate(axes.flat, page * 28):
            with np.load(
                runs / "beats" / f"{index:02}.npz", allow_pickle=False
            ) as archive:
                bounds, choice, groups = (
                    archive["bounds"],
                    archive["choice"],
                    archive["groups"],
                )
            title = f"#{index + 1:02}"
            for j in np.argsort(choice):
                color = ("#bababa", "#1663b9", "#c93424")[choice[j]]
                for k, lead in enumerate((1, 6, 10)):
                    ax.plot(
                        np.arange(460) + k * 480, groups[j, lead], color=color, lw=1
                    )
                if choice[j]:
                    kind = "PVC" if choice[j] == 2 else "Sinus"
                    title += f"   {kind} {j + 1} (n={bounds[j, 2]})"
            ax.set_title(title if 2 in choice else title + "   No PVC", fontsize=9)
            ax.set_xticks([200, 680, 1160], ["II", "V1", "V5"])
            ax.set_yticks([])
        fig.savefig(dest, dpi=105)
        plt.close(fig)
