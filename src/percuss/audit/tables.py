"""把十八个世界与试验组的配对结果排成检查表。"""

from percuss.audit.controls import TRAINING
from percuss.metrics.bootstrap import cell
from percuss.metrics.classification import COARSE


def tables(output: dict) -> str:
    """检查日志保留主结果，全量表可由报告直接链接。"""
    lines = [
        "# 错的世界逐项结果",
        "",
        "各格为估计值和按病人配对重抽 2000 次的 95% 区间。比例以 0 到 1 表示，损失用自然对数。x0 至 x3 为误差倍数，pvc 为只看早搏，body 为单一身体。pilot 为试验组。",
        "",
        "## 主要比较",
        "",
        "覆盖下降取零改动减该世界。最后一列是两个下降量之差，负值表示 2 倍掉得更少。",
        "",
        "| 世界 | 2 倍覆盖 | 下降 | 损失 | 大小 | 0 倍覆盖 | 下降 | 损失 | 大小 | 下降差 |",
        "|---|" + "---:|" * 9,
    ]
    for name, r in output.items():
        if name == "pilot":
            continue
        columns = []
        for m in ("x2", "x0"):
            columns.extend(
                [
                    r["scores"][m + ".site_cover"],
                    r["base_minus_world"][m]["site_cover"],
                    r["scores"][m + ".site_loss"],
                    r["scores"][m + ".site_size"],
                ]
            )
        columns.append(r["comparisons"]["x2_minus_x0"]["drop_site_cover"])
        lines.append(f"| {name} | " + " | ".join(map(cell, columns)) + " |")
    lines += [
        "",
        "## 左右",
        "",
        "每个格子先列模型，再列只看 V2 的结果。两者分别使用同一折和同一种训练库。自信指把握至少八成。",
        "",
        "| 世界 | 训练 | AUC | 第一名答对 | 把握 | 覆盖 | 大小 | 损失 | 真左自信错 | 真右自信错 | 自信比例 | 自信时答对 | 自信时把握 |",
        "|---|---|" + "---:|" * 11,
    ]
    for name, r in output.items():
        s = r["scores"]
        for method in TRAINING:
            rival = "v2_body" if method == "body" else "v2"
            columns = [
                cell(s[method + ".side_" + k]) + "<br>" + cell(s[rival + ".side_" + k])
                for k in (
                    "auc",
                    "top",
                    "claim",
                    "cover",
                    "size",
                    "loss",
                    "wrong_left",
                    "wrong_right",
                    "confident",
                    "confident_top",
                    "confident_claim",
                )
            ]
            lines.append(f"| {name} | {method} | " + " | ".join(columns) + " |")
    lines += [
        "",
        "## 十一个部位与三组右侧粗对比",
        "",
        "右侧三项为组内 AUC。自信错以各真实侧有明确部位的心跳为分母。",
        "",
        "| 世界 | 训练 | 第一名答对 | 把握 | 覆盖 | 大小 | 损失 | 真左自信错 | 真右自信错 | 壁与间隔 | 左右窦和间隔 | 瓣上与瓣下 | 常见四个覆盖 | 均匀损失 |",
        "|---|---|" + "---:|" * 12,
    ]
    for name, r in output.items():
        s = r["scores"]
        for method in TRAINING:
            columns = [
                cell(s[method + "." + k])
                for k in (
                    "site_top",
                    "site_claim",
                    "site_cover",
                    "site_size",
                    "site_loss",
                    "site_wrong_left",
                    "site_wrong_right",
                    *COARSE,
                )
            ]
            columns.extend(
                [
                    cell(s[k]) if name == "pilot" else "—"
                    for k in ("common_four", "uniform")
                ]
            )
            lines.append(f"| {name} | {method} | " + " | ".join(columns) + " |")
    lines += [
        "",
        "## 痕迹和相似性",
        "",
        "采用 2 倍模型，覆盖按真人部位构成加权。波形相关与宽度按右、左、正常排列。最近邻相关为逐人检索结果的中位数，早搏限细分部位。",
        "",
        "| 世界 | 覆盖 | 大小 | 损失 | I 向上 | V2 原始 AUC | 前窦概率 | 余弦 | 幅度比 | 前窦变化 | 宽度（ms） | 波形相关 | 早搏最像 | 同部位 | 正常最像 |",
        "|---|" + "---:|" * 14,
    ]
    for name, r in output.items():
        s = r["scores"]
        columns = [
            cell(s[k])
            for k in (
                "x2.matched_cover",
                "x2.matched_size",
                "x2.matched_loss",
                "positive_I",
                "raw_v2_auc",
                "prob_6",
            )
        ]
        columns.extend(
            [
                cell(r["trace"][k]) if name != "base" else "—"
                for k in ("area_cosine", "area_ratio", "delta_prob_6")
            ]
        )
        columns.extend(
            [
                "<br>".join(cell(s[k + "_" + t]) for t in ("right", "left", "sinus"))
                if k + "_left" in s
                else "—"
                for k in ("width", "corr")
            ]
        )
        columns.extend(
            [cell(s[k]) for k in ("nearest_pvc", "matched_agreement", "nearest_sinus")]
        )
        lines.append(f"| {name} | " + " | ".join(columns) + " |")
    return "\n".join(lines) + "\n"
