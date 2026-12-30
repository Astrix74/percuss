"""生成技术报告的插图。成绩只取自仓库里公布的汇总，心脏图由平均心脏重新计算。

运行 uv run python -m checks figures 写入 docs/figures/。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.spatial import KDTree
from scipy.stats import binomtest

from checks.pages.explore import ATLAS, correlation, select, waveform
from checks.pages.reference import valve
from checks.published import NUMBERS
from percuss.anatomy.heart import alignment, load_heart, section
from percuss.anatomy.sites import NAMES
from percuss.anatomy.torso import load_torso
from percuss.physics.activation import Activation
from percuss.physics.ecg import ecg
from percuss.physics.leadfield import Grid, cached_boundary
from percuss.signal.prepare import LEADS
from percuss.simulate.patient import Pose, patient, position
from percuss.sources import heart_vtk, verified

TARGET = Path("docs/figures")
INK, SOFT, FAINT = "#1a1a19", "#6b6a65", "#c9c8c2"
REAL, SIMULATED = "#eb6834", "#2a78d6"
# A 与 B 波形几乎重合，粗线在下、细线在上才能同时看见。
ORIGINS = {"A": ("#eb6834", 3.0), "B": (INK, 1.0), "C": ("#1baf7a", 1.2)}
STEPS = np.arange(0, 201, 20)
EARLY = LinearSegmentedColormap.from_list(
    "激动时间", ["#0d366b", "#256abf", "#6da7ec", "#cde2fb", "#f4f8fe"]
).resampled(len(STEPS) - 1)
DASH = (0, (4, 3))
STYLE: dict = {
    "font.family": ["Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei"],
    "font.size": 9,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.unicode_minus": False,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
}


def head(ax: Axes, letter: str, title: str) -> None:
    """每幅分图左上角写编号和标题，标题说出读者能看到的结论。"""
    ax.set_title(title, loc="left", fontsize=10, pad=12, color=INK)
    ax.text(
        -0.02,
        1.055,
        letter,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=12,
        fontweight="bold",
    )


def save(figure: Figure, name: str) -> None:
    """存成固定分辨率的白底图片，文档在没有中文字体的机器上也能看。"""
    TARGET.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        TARGET / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white"
    )
    plt.close(figure)


def scores(numbers: dict) -> None:
    """真人左右判断与简单方法的比较，以及名单标称把握与实际覆盖率的关系。"""
    figure, (a, b) = plt.subplots(
        1, 2, figsize=(9.2, 3.5), gridspec_kw={"wspace": 0.42}
    )
    sides = numbers["afterwards"]["sides"]
    rows = [
        ("模拟训练的网络", sides["校准后"]["correct"]),
        ("只看 V2 一条波形", sides["只看 V2"]["correct"]),
        ("80 位真人训练的逻辑回归", sides["逻辑回归"]["correct"]),
        ("全部猜右侧", 182),
    ]
    for i, (_, correct) in enumerate(rows):
        color = REAL if i == 0 else SOFT
        bounds = binomtest(correct, 234).proportion_ci(method="wilson")
        a.plot([100 * bounds.low, 100 * bounds.high], [i, i], color=color, lw=1.6)
        a.plot(100 * correct / 234, i, "o", ms=7, color=color)
        a.text(
            100 * correct / 234, i - 0.27, f"{correct} 人", ha="center", fontsize=8.5
        )
    a.set_yticks(range(len(rows)), [name for name, _ in rows])
    a.set_ylim(3.6, -0.6)
    a.set_xlim(70, 100)
    a.set_xlabel("左右判对的比例（%），共 234 人")
    head(a, "a", "分左右：没有胜过只看 V2")

    sites = numbers["afterwards"]["sites"]
    b.plot([50, 100], [50, 100], color=INK, lw=0.8, ls=DASH)
    b.text(97, 90, "完全相符", fontsize=8, color=SOFT, ha="center")
    for name, face, shift in (("校准前", "white", -5), ("校准后", REAL, 4)):
        levels = sites[name]["levels"]
        x = [100 * v["claimed"] for v in levels.values()]
        y = [100 * v["coverage"] for v in levels.values()]
        b.plot(x, y, color=REAL, lw=1.6, marker="o", ms=6, mfc=face, mew=1.4)
        b.text(x[0] - 1, y[0] + shift, name, fontsize=8.5, ha="left")
    b.set_xlim(50, 100)
    b.set_ylim(35, 101)
    b.set_xlabel("名单自称包含真实部位的概率（%）")
    b.set_ylabel("名单实际包含真实部位（%）")
    head(b, "b", "报把握：校准前过度自信，校准后基本相符")
    save(figure, "scores")


def worth() -> None:
    """真人数量变化时三种做法的损失，两道考题各用自己的纵轴。"""
    source = json.loads(Path("docs/research/patient-value.json").read_text())
    rows = {
        "real": ("只用真人", REAL),
        "both": ("真人加虚拟病人", SIMULATED),
        "formula": ("只用公式（仅左右）", "#1baf7a"),
    }
    titles = {
        "site": ("a", "右侧六个部位：加虚拟病人几乎不变", "151 人"),
        "side": ("b", "左右：真人很少时有好处，公式也能做到", "234 人"),
    }
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw={"wspace": 0.3})
    for ax, (task, (letter, title, people)) in zip(axes, titles.items(), strict=True):
        curve = source[task]["curve"]
        n = [row["n"] for row in curve]
        if task == "site":
            y = [row["arms"]["frequency"]["loss"] for row in curve]
            ax.plot(n, y, color=SOFT, lw=1.2, ls=DASH, label="只按常见程度猜")
        for name, (text, color) in rows.items():
            if name not in curve[0]["arms"]:
                continue
            y = [row["arms"][name]["loss"] for row in curve]
            ax.plot(
                n, y, color=color, lw=1.6, marker="o", ms=5, mec="white", label=text
            )
        ax.set_xscale("log")
        ax.set_xticks(n, [f"{v:.0f}" for v in n], fontsize=7.5)
        ax.minorticks_off()
        ax.set_xlabel("用来学习的真人数量（对数刻度）")
        ax.set_ylabel(f"平均损失，越低越好（{people}）")
        head(ax, letter, title)
    # 两幅图的线不完全相同，合并后每条只列一次。
    entries: dict[str, Line2D] = {}
    for ax in axes:
        for handle, text in zip(*ax.get_legend_handles_labels(), strict=True):
            entries.setdefault(text, handle)
    figure.legend(
        list(entries.values()),
        list(entries),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=4,
        frameon=False,
    )
    save(figure, "worth")


def pairs() -> None:
    """并列展示模拟五折与真人五种子集成的逐对排序成绩。"""
    source = json.loads(Path("src/percuss/viewer/pairs.json").read_text())
    left = {"LCC", "AMC"}
    groups = {1: "一左一右\n12 对", 2: "同在左侧\n1 对", 0: "同在右侧\n15 对"}
    figure, ax = plt.subplots(figsize=(6.2, 3.5))
    for column, (sides, title) in enumerate(groups.items()):
        rows = [r for r in source["pairs"] if len({r["a"], r["b"]} & left) == sides]
        x0, x1 = 1.5 * column, 1.5 * column + 0.72
        for row in rows:
            y = [100 * row["simulated"], 100 * row["real"]]
            ax.plot([x0, x1], y, color=FAINT, lw=0.8, zorder=1)
        for x, key, color in ((x0, "simulated", SIMULATED), (x1, "real", REAL)):
            y = [100 * row[key] for row in rows]
            ax.scatter(
                [x] * len(y),
                y,
                s=20,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
                clip_on=False,
            )
            if len(y) > 1:
                ax.plot(
                    [x - 0.17, x + 0.17],
                    [np.median(y)] * 2,
                    color=INK,
                    lw=1.6,
                    zorder=4,
                )
        ax.text((x0 + x1) / 2, 27, title, ha="center", va="top")
    ax.axhline(50, color=INK, lw=0.8, ls=DASH)
    ax.text(-0.3, 50.8, "50% 等于猜", va="bottom", fontsize=8, color=SOFT)
    ax.set_xticks([])
    ax.set_xlim(-0.35, 4.15)
    ax.set_ylim(30, 101)
    ax.set_ylabel("两个部位排对次序的可能性（%）")
    handles = [
        *(
            Line2D([], [], marker="o", ls="", color=c, ms=5.5)
            for c in (SIMULATED, REAL)
        ),
        Line2D([], [], color=INK, lw=1.6),
    ]
    ax.legend(
        handles,
        ["模拟", "真人", "中位数"],
        loc="lower left",
        frameon=False,
        fontsize=8,
        borderaxespad=0,
    )
    save(figure, "pairs")


def gap(numbers: dict) -> None:
    """同样人数能学到多少，以及真人右侧早搏的分散是模拟的几成。"""
    figure, (a, b) = plt.subplots(
        1,
        2,
        figsize=(9.2, 3.2),
        gridspec_kw={"wspace": 0.75, "width_ratios": [0.8, 1.2]},
    )
    learned = numbers["gap"]["learning"]
    colors = {"虚拟病人": SIMULATED, "真人": REAL, "打乱标签": SOFT}
    for i, (name, color) in enumerate(colors.items()):
        value = round(learned[name]["gain"], 2) + 0.0
        a.plot([0, value], [i, i], color=color, lw=1.6)
        a.plot(value, i, "o", ms=7, color=color, clip_on=False)
        a.text(value + 0.03, i, f"{value:.2f}", va="center", fontsize=8.5)
    a.axvline(0, color=INK, lw=0.7)
    a.set_yticks(range(3), ["虚拟病人", "真人", "真人，打乱部位名"])
    a.set_ylim(2.6, -0.6)
    a.set_xlim(-0.03, 0.85)
    a.set_xlabel("比只按人数猜，损失降低多少")
    head(a, "a", "同样 202 人，真人几乎学不会")

    spread = numbers["gap"]["spread"]
    order = ["整个波形", *(k for k in spread if k not in ("整个波形", "部位之间"))]
    for i, name in enumerate([*order, "部位之间"]):
        row = spread[name]
        low, high, middle = (
            100 * v / row["simulated"] for v in (*row["ci95"], row["real"])
        )
        b.plot([low, high], [i, i], color=REAL, lw=1.6)
        b.plot(middle, i, "o", ms=6, color=REAL)
    b.axvline(100, color=SIMULATED, lw=1.2)
    b.text(99, -0.75, "与模拟相同", ha="right", fontsize=8, color=SOFT)
    b.set_yticks(range(len(order) + 1), [*order, "各部位平均波形之间"])
    b.set_ylim(len(order) + 0.6, -1)
    b.set_xlim(0, 105)
    b.set_xlabel("真人的方差占模拟的比例（%）")
    head(b, "b", "模拟夸大了右侧早搏的差别")
    save(figure, "gap")


def origins(
    wave: list[np.ndarray], site: np.ndarray, xyz: np.ndarray
) -> dict[str, int]:
    """A 和 B 取波形最像的一对左右起点，C 取游离壁最靠中间的起点，不按结果好坏挑选。"""
    left = (site < 6) | (site == NAMES.index("LV"))
    pairs = [(i, j) for i in np.flatnonzero(left) for j in np.flatnonzero(~left)]
    a, b = max(pairs, key=lambda pair: correlation(wave[pair[0]], wave[pair[1]]))
    wall = np.flatnonzero(site == NAMES.index("FreeWall"))
    middle = np.linalg.norm(xyz[wall] - xyz[wall].mean(0), axis=1).argmin()
    return {"A": int(a), "B": int(b), "C": int(wall[middle])}


def anatomy(data: Path, runs: Path) -> dict:
    """按典型姿势算出 192 个起点的激动时间和心电图，再选出 A、B、C 三处。"""
    heart, torso = load_heart(runs / "hearts/average.npz"), load_torso(data, 0)
    align = alignment(heart, heart)
    rotation, offset, _ = position(heart, torso, align, Pose())
    grid = Grid(cached_boundary(torso, runs / "fields/0.npz"))
    person = patient(heart, torso, grid, align)
    with np.load(runs / ATLAS.relative_to("runs")) as z:
        source = select(heart, z["centers"])
    xyz = heart.nodes @ rotation.T + offset
    slope = person.tissue.slope
    times = Activation(heart, person.tissue).pace(source)
    waves = [waveform(person.weights, t, slope) for t in times]
    chosen = origins(waves, heart.site[source], xyz[source])

    raw = heart_vtk(verified(data, "hearts", "average.tar.gz"))
    points = section(raw, "POINTS", 3)
    cells = section(raw, "CELLS", 5, dtype=np.int32)[:, 1:]
    tags = section(raw, "SCALARS ID", count=len(cells), dtype=np.int32)
    _, inverse = np.unique(cells[np.isin(tags, (1, 2))], return_inverse=True)
    solid = pv.UnstructuredGrid({pv.CellType.TETRA: inverse.reshape(-1, 4)}, heart.fine)
    wall = solid.extract_surface(
        algorithm="dataset_surface", pass_pointid=False, pass_cellid=False
    ).smooth_taubin(n_iter=40, pass_band=0.05)
    if not isinstance(wall, pv.PolyData):
        raise TypeError("表面提取未返回心室网格")
    wall.points = np.asarray(wall.points) @ rotation.T + offset
    # 传导在较粗的节点上计算，用邻近节点加权平均得到表面各点的时间。
    distance, near = KDTree(xyz).query(wall.points, k=12)
    weight = np.exp(-((distance / 3) ** 2)) + 1e-9
    weight /= weight.sum(1, keepdims=True)
    for key, i in chosen.items():
        wall[key] = (times[i][near] * weight).sum(1)
    rings = {
        name: np.array(
            valve(points[np.unique(cells[tags == t])] @ rotation.T + offset)["ring"]
        )
        for name, t in (("二尖瓣", 7), ("三尖瓣", 8), ("主动脉瓣", 9), ("肺动脉瓣", 10))
    }
    header = Path("viewer/explore.bin").read_bytes()
    size = int.from_bytes(header[4:8], "little")
    answers = json.loads(header[8 : 8 + size])["worlds"][0]["answers"]
    return {
        "wall": wall,
        "rings": rings,
        "xyz": {k: xyz[source[i]] for k, i in chosen.items()},
        "site": {k: NAMES[heart.site[source[i]]] for k, i in chosen.items()},
        "left": {k: answers[i]["left"] for k, i in chosen.items()},
        "wave": {k: ecg(person.weights, times[i], slope) for k, i in chosen.items()},
        "similar": correlation(waves[chosen["A"]], waves[chosen["B"]]),
    }


# 躯干坐标的 x、y、z 依次朝病人左侧、后方、上方。每个视角写观察方向和画面的上方。
VIEWS = {
    "正面": (np.array([0, -1, 0]), np.array([0, 0, 1])),
    "上方": (np.array([0, 0, 1]), np.array([0, 1, 0])),
}
HALF = 62.0  # 画面半宽，单位毫米。


def flat(points: np.ndarray, center: np.ndarray, view: str) -> np.ndarray:
    """把三维点投到画面上，与渲染图使用同一比例。"""
    axis, up = VIEWS[view]
    return np.stack(
        [(points - center) @ np.cross(up, axis), (points - center) @ up], -1
    )


def shot(wall: pv.PolyData, view: str, key: str | None) -> np.ndarray:
    """渲染一幅正交视图。给出起点时画等时图，每 20 ms 一档，否则只画外形。"""
    axis, up = VIEWS[view]
    plotter = pv.Plotter(off_screen=True, window_size=[1400, 1400])
    plotter.background_color = pv.Color("white")
    plotter.enable_anti_aliasing("ssaa")
    light = {"ambient": 0.8, "diffuse": 0.23, "specular": 0, "smooth_shading": True}
    if key:
        plotter.add_mesh(
            wall,
            scalars=key,
            cmap=EARLY,
            clim=(STEPS[0], STEPS[-1]),
            n_colors=EARLY.N,
            interpolate_before_map=True,
            show_scalar_bar=False,
            **light,
        )
        lines = wall.contour(STEPS[1:-1].tolist(), scalars=key)
        if not isinstance(lines, pv.PolyData):
            raise ValueError("等时线提取失败")
        plotter.add_mesh(
            lines, color=INK, line_width=2, lighting=False, show_scalar_bar=False
        )
    else:
        plotter.add_mesh(wall, color="#dddcd6", **light)
    center = np.array(wall.center)
    plotter.camera_position = [tuple(center + 300 * axis), tuple(center), tuple(up)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = HALF
    image = plotter.screenshot(return_img=True)
    plotter.close()
    if image is None:
        raise RuntimeError("心室视图未生成")
    return np.asarray(image)


def label(
    ax: Axes, text: str, at: np.ndarray, to: tuple[float, float], **style
) -> None:
    """用细引线把名字放在图形外面。"""
    ax.annotate(
        text,
        (at[0], at[1]),
        to,
        ha="center",
        va="center",
        color=INK,
        arrowprops={"arrowstyle": "-", "lw": 0.6, "color": SOFT, "shrinkB": 1},
        zorder=6,
        **style,
    )


def heart(data: Path, runs: Path) -> None:
    """起点位置、三处起点的激动次序，以及它们在体表形成的十二导联心电图。"""
    scene = anatomy(data, runs)
    wall, center = scene["wall"], np.array(scene["wall"].center)
    width, height = 10.6, 5.8
    side = 0.225
    figure = plt.figure(figsize=(width, height))

    def panel(column: int, view: str, key: str | None) -> Axes:
        """四幅心脏图等宽排成一行，坐标单位都是毫米。"""
        ax = figure.add_axes(
            (0.01 + column * 0.236, 0.515, side, side * width / height)
        )
        ax.imshow(shot(wall, view, key), extent=(-HALF, HALF, -HALF, HALF))
        ax.axis("off")
        letter = "abcd"[column]
        title = f"从 {key} 开始" if key else "起点位置（从上往下看）"
        ax.text(0, 1, letter, transform=ax.transAxes, fontsize=12, fontweight="bold")
        ax.text(0.085, 1.004, title, transform=ax.transAxes, fontsize=10)
        return ax

    def dot(ax: Axes, key: str, view: str, shift: tuple[float, float]) -> None:
        """标出起点，字母放在图外。"""
        x, y = flat(scene["xyz"][key], center, view)
        ax.plot(
            x, y, "o", ms=5.5, color=ORIGINS[key][0], mec="white", mew=0.8, zorder=7
        )
        label(
            ax, key, np.array([x, y]), (x + shift[0], y + shift[1]), fontweight="bold"
        )

    ax = panel(0, "上方", None)
    for name, to in (
        ("主动脉瓣", (-46, 28)),
        ("肺动脉瓣", (38, -46)),
        ("二尖瓣", (38, 47)),
        ("三尖瓣", (-50, -30)),
    ):
        ring = flat(scene["rings"][name], center, "上方")
        ax.plot(*np.vstack([ring, ring[:1]]).T, color=INK, lw=0.8)
        nearest = ring[np.linalg.norm(ring - np.array(to), axis=1).argmin()]
        label(ax, name, nearest, to, fontsize=8)
    for key, shift in (("A", (26, 13)), ("B", (-15, -17)), ("C", (-14, -9))):
        dot(ax, key, "上方", shift)
    for text, x, y in (("前", -8, -56), ("后", 14, 55), ("右", -60, 4), ("左", 60, 4)):
        ax.text(x, y, text, fontsize=8, color=SOFT, ha="center", va="center")

    places = {
        "A": "左侧，主动脉瓣左右冠窦交界",
        "B": "右侧，肺动脉瓣右窦",
        "C": "右侧，右室流出道游离壁",
    }
    for column, key in enumerate(ORIGINS, 1):
        ax = panel(column, "正面", key)
        if key == "C":
            dot(ax, key, "正面", (-44, 4))
        p = scene["left"][key]
        chance = "不到 1%" if p < 0.01 else f"{100 * p:.0f}%"
        ax.text(
            0.5,
            -0.015,
            f"{places[key]}\n模型给左侧的概率：{chance}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.5,
            linespacing=1.5,
        )
        if column == 1:
            for text, x, y in (("右", -58, 8), ("左", 58, 12)):
                ax.text(x, y, text, fontsize=8, color=SOFT, ha="center")
            ax.plot([-52, -32], [-50, -50], color=INK, lw=1.2)
            ax.text(-42, -47.5, "20 mm", ha="center", fontsize=7.5)
    bar = figure.colorbar(
        plt.cm.ScalarMappable(BoundaryNorm(STEPS, EARLY.N), EARLY),
        cax=figure.add_axes((0.962, 0.6, 0.009, 0.27)),
        ticks=STEPS[::2].tolist(),
    )
    bar.outline.set_linewidth(0.5)  # type: ignore[operator]
    bar.ax.tick_params(labelsize=8)
    bar.ax.set_title("激动时间\n（ms）", fontsize=8, pad=6)
    leads(figure, scene["wave"])
    apart = np.linalg.norm(scene["xyz"]["A"] - scene["xyz"]["B"])
    print(f"A 与 B 相距 {apart:.1f} mm，波形相关 {scene['similar']:.3f}。")
    save(figure, "heart")


def leads(figure: Figure, waves: dict[str, np.ndarray]) -> None:
    """十二条导联按同一幅度和时间比例画，三处起点叠在一起。"""
    peak = max(np.abs(w).max() for w in waves.values())
    grid = figure.add_gridspec(
        2,
        6,
        left=0.02,
        right=0.985,
        bottom=0.085,
        top=0.36,
        wspace=0.09,
        hspace=0.05,
        height_ratios=[0.85, 1.7],
    )
    for i, name in enumerate(LEADS):
        limb = i < 6
        ax = figure.add_subplot(grid[i // 6, i % 6])
        ax.axhline(0, color="#d8d7d1", lw=0.6, zorder=0)
        for order, key in enumerate(("C", "A", "B"), 1):
            color, line = ORIGINS[key]
            wave = waves[key][i] / peak
            ax.plot(np.arange(len(wave)) - 30, wave, color=color, lw=line, zorder=order)
        ax.set_xlim(-10, 200)
        ax.set_ylim(*((-0.3, 0.55) if limb else (-1.05, 0.65)))
        ax.text(-8, 0.5, name, fontsize=8.5, va="top")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(not limb)
        ax.set_xticks([0, 100, 200])
        ax.tick_params(labelsize=8, labelbottom=not limb, bottom=not limb)
    figure.text(0.5, 0.012, "起点发出信号后的时间（ms）", ha="center")
    figure.text(0.01, 0.392, "e", fontsize=12, fontweight="bold")
    figure.text(
        0.03, 0.3935, "十二导联心电图：A 和 B 几乎重合，C 明显不同", fontsize=10
    )
    figure.legend(
        [Line2D([], [], color=c, lw=w) for c, w in ORIGINS.values()],
        list(ORIGINS),
        loc="lower right",
        bbox_to_anchor=(0.99, 0.375),
        ncol=3,
        frameon=False,
        handlelength=1.8,
    )


def figures(data: Path, runs: Path) -> None:
    """依次写出报告和专题记录的插图。"""
    numbers = json.loads(NUMBERS.read_text())
    with plt.rc_context(STYLE):
        scores(numbers)
        pairs()
        gap(numbers)
        worth()
        heart(data, runs)
