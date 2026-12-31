"""第一阶段报告和论文共用的颜色、字体和坐标轴。checks figures 和 checks paper 分别输出到 docs/figures/ 和 paper/figures/。"""

INK, SOFT, FAINT = "#1a1a19", "#6b6a65", "#c9c8c2"
REAL, SIMULATED = "#eb6834", "#2a78d6"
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
