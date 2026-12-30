"""核对真人检验模型及 V2 对照的文件，组合单人报告所需的数据。"""

import numpy as np
from scipy.special import expit

from percuss.anatomy.sites import DETAILED, NAMES, PATCH_SITE
from percuss.infer import bundle
from percuss.infer.locate import Answer, locate, region
from percuss.metrics.classification import SITE_MATRIX, detailed, side
from percuss.signal import beats
from percuss.signal.prepare import INDEPENDENT, LEADS, fraction
from percuss.viewer.record import Recording

CALIBRATION_WARNING = "左侧概率按左侧约占两成的病人校准，左侧更常见的人群可能不准。"


class NoEctopic(Exception):
    """自动分拍没有找到可信早搏时，停止定位并保留各组摘要。"""


def select(
    groups: list[beats.Cluster], beat: int | None
) -> tuple[beats.Cluster, beats.Cluster | None]:
    """先确认记录可以定位，人工改选只替换早搏组，正常心跳按原规则重选。"""
    pvc, sinus = beats.choose(groups)
    if pvc is None:
        summary = "，".join(
            f"第 {i} 组 {g.count} 次，宽度 {g.width} ms"
            for i, g in enumerate(groups, 1)
        )
        raise NoEctopic(
            "未检出可信早搏。" + (summary + "。" if summary else "未检出完整心跳组。")
        )
    if beat is not None:
        if not 1 <= beat <= len(groups):
            raise ValueError(f"--beat 的组编号须在 1 至 {len(groups)} 之间。")
        pvc = groups[beat - 1]
        reason = beats.rejection(pvc, beats.baseline(groups))
        if reason:
            raise ValueError(reason)
        sinus = beats.normal(groups, pvc)
    return pvc, sinus


def sites(answer: Answer) -> tuple[list[dict], float]:
    """保留全部部位的概率，只在真人检验有细分记录的十一类里选候选。"""
    all_sites = answer.patches @ SITE_MATRIX
    scores = detailed(answer.patches[None])[0]
    candidates = DETAILED[region(scores)]
    conditional = dict(zip(DETAILED, scores.tolist(), strict=True))
    left = side(np.arange(len(NAMES)))
    rows = [
        {
            "name": NAMES[i],
            "side": "左" if left[i] else "右",
            "probability": float(all_sites[i]),
            "conditional": conditional.get(i),
            "candidate": i in candidates,
        }
        for i in np.argsort(-all_sites, kind="stable")
    ]
    outside = ~np.isin(np.arange(len(NAMES)), DETAILED)
    return rows, float(all_sites[outside].sum())


def report(record: Recording, beat: int | None) -> dict:
    """用研究流程选拍并推断，导出波形、概率和不下结论的原因。"""
    groups = beats.split(record.signal, record.fs)
    pvc, sinus = select(groups, beat)
    params = bundle.verify()
    p = pvc.beat("ectopic")
    s = sinus.beat("sinus") if sinus else None
    answer = locate(bundle.MODEL, p, s)
    ratio = float(fraction(p.signal[None].astype(float))[0])
    v2 = float(expit(params["intercept"] + params["slope"] * ratio))
    rows, outside = sites(answer)
    warnings = [
        "仅供研究和教学，不能用于诊断。",
        CALIBRATION_WARNING,
        "候选名单假定起点属于真人检验评分的 11 个部位。其余四类的合计概率未经检验。",
    ]
    if record.simulated:
        warnings.insert(1, "这是模拟数据。")
    if record.duration_warning:
        warnings.append(record.duration_warning)
    if beat is not None:
        warnings.append("本次由人工选择早搏。真人检验没有包含人工改选的情况。")
    if s is None:
        warnings.append("未找到正常心跳。真人检验的主要评分没有包含这种情况。")
    numbers = {id(g): i for i, g in enumerate(groups, 1)}
    return {
        "version": 1,
        "model": {"name": bundle.MODEL.name, "sha256": bundle.SHA256},
        "record": {
            "fs": record.fs,
            "duration": record.duration,
            "simulated": record.simulated,
            "manual": beat is not None,
            "warnings": warnings,
            "groups": [
                {"number": i, "count": g.count, "width": g.width, "valid": g.valid}
                for i, g in enumerate(groups, 1)
            ],
            "pvc": numbers[id(pvc)],
            "sinus": numbers.get(id(sinus)),
        },
        "left": answer.left,
        "v2": {"ratio": ratio, "left": v2},
        "patches": answer.patches.tolist(),
        "sites": rows,
        "outside": outside,
        "abstain": answer.abstain,
        "leads": {
            "names": [LEADS[i] for i in INDEPENDENT],
            "ms": list(range(-88, 112, 5)),
            "pvc": p.signal.tolist(),
            "sinus": s.signal.tolist() if s else None,
        },
        "matches": [
            {
                "site": NAMES[PATCH_SITE[m.patch]],
                "correlation": m.correlation,
                "wave": m.wave.tolist(),
            }
            for m in answer.matches
        ],
    }
