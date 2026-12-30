"""用同一份结构化结果生成终端结论和离线网页。"""

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from percuss.anatomy.sites import CHINESE


def html(payload: str) -> str:
    """只在数据节点嵌入 JSON，避免输入中的结束标签提前闭合脚本。"""
    escapes = {ord(c): f"\\u{ord(c):04x}" for c in "<>&\u2028\u2029"}
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    return template.replace("__PERCUSS_REPORT__", payload.translate(escapes))


def percent(probability: float) -> str:
    """与网页使用同一精度，不把极端概率写成确定。"""
    if 0 < probability < 0.001:
        return "<0.1%"
    if 0.999 < probability < 1:
        return ">99.9%"
    rounded = Decimal.from_float(100.0 * probability).quantize(
        Decimal("0.1"), rounding=ROUND_HALF_UP
    )
    return f"{rounded}%"


def conclusion(data: dict) -> str:
    """只读报告数据，让终端和网页给出同一组判断与候选。"""
    record = data["record"]
    lines = ["模拟数据"] if record["simulated"] else []
    for key, title in (("pvc", "选中的早搏"), ("sinus", "对照的正常心跳")):
        group = record["groups"][record[key] - 1]
        lines.append(
            f"{title}：第 {group['number']} 组，{group['count']} 次，宽度 {group['width']} ms"
        )
    p, rule, reason = data["left"], data["v2"]["left"], data["abstain"]
    side = "左" if p >= 0.5 else "右"
    decision = f"不下结论，{reason}。" if reason else f"更可能在{side}侧。"
    lines.extend(
        [
            "",
            f"左右：{decision}模型给左侧的概率 {percent(p)}，只看 V2 的规则 {percent(rule)}。",
        ]
    )
    if (p >= 0.5) != (rule >= 0.5):
        lines.append("模型与 V2 规则的方向不一致。")
    if reason:
        lines.append("名单只供查看，不能当作判断。")
    lines.append("候选部位，合计至少 80%，假定起点属于这 11 个部位：")
    candidates = [s for s in data["sites"] if s["candidate"]]
    width = max(len(CHINESE[s["name"]]) for s in candidates)
    for site in candidates:
        name = CHINESE[site["name"]]
        lines.append(
            f"  {name}{'  ' * (width - len(name) + 1)}{percent(site['probability'])}"
        )
    if (e := data["evidence"]) and not record["manual"]:
        sure = max(p, 1 - p) >= 0.8
        key = "confident" if sure else "uncertain"
        lines.extend(
            [
                "",
                f"同一家医院 {e['patients']} 人五次交叉验证的平均结果，左侧 {e['left']} 人中约 {e['left_correct']:.0f} 人判对，右侧 {e['right']} 人中约 {e['right_correct']:.0f} 人判对。",
                f"把握{'至少' if sure else '不到'}八成的约 {e[key]:.0f} 人中，约 {e[key + '_correct']:.0f} 人判对。",
                f"已知部位的 {e['named']} 人中，名单覆盖率 {e['coverage']:.1%}，平均列出 {e['size']:.1f} 个部位。",
                f"V2 规则在原真人检验中判对 {e['patients']} 人中的 {e['v2_correct']} 人。两种评估方法不同，不能直接比较。",
            ]
        )
    return "\n".join(lines)
