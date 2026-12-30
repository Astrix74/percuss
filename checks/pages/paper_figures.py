"""从已公布的汇总重画两阶段设计及四项结果。uv run python -m checks paper 写入 paper/figures/。"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager

from checks.pages.paper_labels import TEXT
from checks.pages.style import DASH, FAINT, INK, REAL, SIMULATED, SOFT, STYLE

METHODS = ("package", "linear", "published_v4")
COLORS = (REAL, SIMULATED, INK)


def page(height: float) -> Figure:
    """按十六厘米栏宽排版，各图只改变高度。"""
    return plt.figure(figsize=(16 / 2.54, height / 2.54))


def design(t: dict, study: dict, origin: dict) -> Figure:
    """把重复使用的真人分成始终训练和轮流留出的两组。"""
    fig = page(6.8)
    sizes = {
        "pilot": origin["site_counts"]["pilot"]["total"],
        "once": study["sensitivity"]["n"],
        "test": origin["patients"],
        "repeats": origin["repeats"],
        "folds": sum(origin["selection_counts"].values()) // origin["repeats"],
    }
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    for y, stage, row, color in [
        (0.69, "stage1", ("train", "pilot", "once"), SIMULATED),
        (0.19, "stage2", ("fixed", "outer", "inner"), REAL),
    ]:
        ax.text(0.015, y + 0.20, t[stage], color=INK, fontsize=10)
        ax.axhline(y + 0.15, 0.015, 0.985, lw=1.2, color=color)
        for x, name in zip((0.15, 0.50, 0.85), row, strict=True):
            ax.text(
                x,
                y,
                t[name].format(**sizes),
                ha="center",
                va="center",
                linespacing=1.55,
            )
        if stage == "stage2":
            ax.text(0.32, y, "+", fontsize=12, color=SOFT, ha="center", va="center")
        for x in (0.32, 0.68) if stage == "stage1" else (0.68,):
            ax.annotate(
                "",
                (x + 0.035, y),
                (x - 0.035, y),
                arrowprops={"arrowstyle": "->", "lw": 0.9, "color": SOFT},
            )
    return fig


def coverage(t: dict, curves: dict) -> Figure:
    """六个累计门槛各画一点，横轴用名单实际累积的概率。"""
    fig = page(7.4)
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.21, top=0.82, wspace=0.38)
    left.plot([50, 100], [50, 100], ls=DASH, color=FAINT, lw=1)
    for name, color, marker in zip(METHODS, COLORS, ("o", "s", "^"), strict=True):
        rows = [curves[name][key] for key in sorted(curves[name], key=int)]
        claims = [100 * row["claim"] for row in rows]
        for ax, key, scale in [(left, "coverage", 100), (right, "size", 1)]:
            ax.plot(
                claims,
                [scale * row[key] for row in rows],
                color=color,
                marker=marker,
                lw=1.1,
                ms=4,
                label=t[name],
                markerfacecolor="white",
            )
    for ax in (left, right):
        ax.set_xlabel(t["claim"])
        ax.set_xlim(49, 101)
        ax.set_xticks([50, 60, 70, 80, 90, 100])
    left.set_ylabel(t["covered"])
    left.set_ylim(45, 101)
    right.set_ylabel(t["size"])
    right.set_ylim(bottom=0)
    fig.legend(
        *left.get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False
    )
    return fig


def interval(ax: Axes, y: int, row: dict, color: str) -> None:
    """有公布区间时画横线，点表示原始估计。"""
    if "ci95" in row:
        ax.plot(row["ci95"], [y, y], lw=1.3, color=color)
    ax.plot(row["estimate"], y, "o", ms=4.7, color=color)


def differences(t: dict, origin: dict) -> Figure:
    """把事前写定的两项与事后增加的五项分开，逐行注明谁减谁。"""
    fig = page(8.6)
    ax = fig.add_axes((0.58, 0.17, 0.40, 0.81))
    ax.axvline(0, color=SOFT, lw=0.75, ls=DASH)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.set_ylim(8.6, -0.6)
    ax.set_xlim(-0.185, 0.04)
    ax.set_xticks([-0.15, -0.1, -0.05, 0])
    ax.set_xlabel(t["difference"])
    for y, title in [(0, "planned"), (3, "posthoc")]:
        ax.text(
            -1.42,
            y,
            t[title],
            fontsize=10,
            va="center",
            transform=ax.get_yaxis_transform(),
        )
        ax.plot(
            [-1.42, 1],
            [y + 0.44, y + 0.44],
            transform=ax.get_yaxis_transform(),
            color=FAINT,
            lw=0.6,
            clip_on=False,
        )
    for i, (name, key) in enumerate(
        [("procedure", "procedure_minus_posthoc"), ("package", "package_posthoc")]
    ):
        comparisons = [(1 + i, "linear", origin["minus_linear"][name])]
        comparisons.extend(
            (j, other, values)
            for j, (other, values) in enumerate(origin[key].items(), 4 + 2 * i)
        )
        for y, other, values in comparisons:
            label = f"{t[name]} − {t[other]}"
            ax.text(-1.42, y, label, va="center", transform=ax.get_yaxis_transform())
            interval(ax, y, values["loss"], (SIMULATED, REAL)[i])
    return fig


def pairs(t: dict, rows: list[dict], right: dict) -> Figure:
    """左图只用 v4 逐对连接，右图从同折比较的汇总读取均值和区间。"""
    fig = page(7.8)
    left = fig.add_axes((0.105, 0.2, 0.385, 0.65))
    means = fig.add_axes((0.76, 0.2, 0.22, 0.65))
    labels = []
    for i, (sides, title) in enumerate(
        ((1, "both"), (2, "both_left"), (0, "both_right"))
    ):
        group = [r for r in rows if len({r["a"], r["b"]} & {"LCC", "AMC"}) == sides]
        labels.append(f"{t[title]}\n({len(group)})")
        x = [i - 0.22, i + 0.22]
        for row in group:
            left.plot(x, [row["simulated"], row["real"]], color=FAINT, lw=0.9, zorder=1)
        for pos, key, name, color in zip(
            x,
            ("simulated", "real"),
            ("虚拟病人", "真人"),
            (SIMULATED, REAL),
            strict=True,
        ):
            left.scatter(
                [pos] * len(group),
                [r[key] for r in group],
                s=16,
                color=color,
                edgecolor="white",
                linewidth=0.4,
                label=t[name] if i == 0 else None,
                zorder=2,
            )
    left.set_xticks([0, 1, 2], labels)
    left.set_ylabel(t["auc"])
    left.set_title(t["v4"].format(n=len(rows)), fontsize=9.5, pad=10)
    left.legend(
        loc="lower left", fontsize=8, frameon=False, handletextpad=0.25, borderpad=0.1
    )
    left.set_ylim(0.28, 1.04)
    for i, (method, color) in enumerate(zip(METHODS, COLORS, strict=True)):
        interval(means, i, right[method], color)
    means.set_title(
        t["right"].format(n=right["pairs"]), fontsize=9.5, pad=10, loc="right"
    )
    means.set_yticks(range(3), [t[m] for m in METHODS], fontsize=8)
    means.set_ylim(2.5, -0.5)
    means.set_xticks([0.5, 0.6, 0.7, 0.8])
    means.set_xlim(0.495, 0.82)
    means.set_xlabel(t["mean"], x=0.35)
    return fig


def gap(t: dict, numbers: dict) -> Figure:
    """用报告图四的六项方差和三项损失，真人方差与区间均除以相应的模拟方差。"""
    fig = page(8.6)
    a = fig.add_axes((0.18, 0.18, 0.21, 0.67))
    b = fig.add_axes((0.75, 0.18, 0.23, 0.67))
    learned = numbers["learning"]
    for i, (name, color) in enumerate(
        zip(("虚拟病人", "真人", "打乱标签"), (SIMULATED, REAL, SOFT), strict=True)
    ):
        gain = learned[name]["gain"]
        a.plot([0, gain], [i, i], lw=1.5, color=color)
        a.plot(gain, i, "o", ms=5, color=color)
        a.text(
            gain + 0.04,
            i,
            f"{gain:.2f}".replace("-0.00", "0.00"),
            va="center",
            fontsize=8,
        )
    a.axvline(0, color=SOFT, lw=0.7)
    a.set_yticks(range(3), [t[k] for k in ("虚拟病人", "真人", "打乱标签")], fontsize=8)
    a.set_ylim(2.6, -0.6)
    a.set_xlim(-0.04, 1)
    a.set_xticks([0, 0.4, 0.8])
    a.set_xlabel(t["gain"], x=0.35)
    a.set_title(t["learn"].format(n=learned["n"]), fontsize=9.5, pad=10)
    spread = numbers["spread"]
    order = [
        "整个波形",
        *(key for key in spread if key not in ("整个波形", "部位之间")),
        "部位之间",
    ]
    for i, key in enumerate(order):
        row = spread[key]
        low, high, middle = [
            v * 100 / row["simulated"] for v in (*row["ci95"], row["real"])
        ]
        b.plot([low, high], [i, i], lw=1.4, color=REAL)
        b.plot(middle, i, "o", ms=5, color=REAL)
    b.axvline(100, color=SIMULATED, lw=1)
    b.text(98, -0.67, t["same"], ha="right", fontsize=8, color=SOFT)
    b.set_yticks(range(len(order)), [t[key] for key in order], fontsize=7.8)
    b.set_ylim(len(order) - 0.45, -1.1)
    b.set_xlim(0, 105)
    b.set_xticks([0, 50, 100])
    b.set_xlabel(t["fraction"], x=0.28)
    b.set_title(t["variability"], fontsize=9.5, pad=10, loc="right")
    return fig


def draw(target: Path) -> None:
    """同一批汇总换两套标签，不向矢量文件写入运行时间。"""

    def read(path: str) -> dict:
        """只打开仓库已有的汇总。"""
        return json.loads(Path(path).read_text(encoding="utf-8"))

    origin = read("docs/research/origin-network.json")
    study = read("study/results.json")
    simulated = read("src/percuss/viewer/pairs.json")["pairs"]
    numbers = read("docs/numbers.json")["gap"]
    fonts = set(fontManager.get_font_names())
    candidates = ["Heiti SC", *STYLE["font.family"]]
    chinese = next((name for name in candidates if name in fonts), None)
    if not chinese:
        raise ValueError("论文插图需要以下中文字体之一：" + "、".join(candidates))
    for index, lang in enumerate(("zh", "en")):
        destination = target / lang
        destination.mkdir(parents=True, exist_ok=True)
        labels = {key: pair[index] for key, pair in TEXT.items()}
        family = ["DejaVu Sans", chinese] if lang == "zh" else ["DejaVu Sans"]
        with plt.rc_context(
            {
                **STYLE,
                "pdf.fonttype": 42,
                "font.family": family,
                "axes.unicode_minus": True,
                "font.size": 8.5,
            }
        ):
            for name, fig in [
                ("design", design(labels, study, origin)),
                ("coverage", coverage(labels, origin["coverage_curve"])),
                ("differences", differences(labels, origin)),
                ("pairs", pairs(labels, simulated, origin["separation"]["right"])),
                ("gap", gap(labels, numbers)),
            ]:
                fig.savefig(
                    destination / f"{name}.pdf",
                    metadata={"CreationDate": None, "ModDate": None},
                )
                plt.close(fig)
