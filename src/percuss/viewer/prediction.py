"""核对真人训练模型及 V2 对照的文件，组合单人报告所需的数据。"""

import numpy as np
from scipy.special import expit

from percuss.anatomy.sites import DETAILED, NAMES
from percuss.infer import bundle, origin
from percuss.infer.locate import region
from percuss.signal import beats
from percuss.signal.prepare import INDEPENDENT, LEADS, fraction
from percuss.viewer.record import Recording

CALIBRATION_WARNING = "左侧概率按左侧约占两成的病人校准，左侧更常见的人群可能不准。"


class MissingBeat(Exception):
    """缺少早搏或正常心跳时，停止定位并保留各组摘要。"""


def select(
    groups: list[beats.Cluster], beat: int | None
) -> tuple[beats.Cluster, beats.Cluster]:
    """先确认记录可以定位，人工改选只替换早搏组，正常心跳按原规则重选。"""
    pvc, sinus = beats.choose(groups)

    def missing(reason: str) -> MissingBeat:
        """退出时列出分组，便于使用者检查。"""
        summary = "，".join(
            f"第 {i} 组 {g.count} 次，宽度 {g.width} ms"
            for i, g in enumerate(groups, 1)
        )
        return MissingBeat(
            reason + (summary + "。" if summary else "未检出完整心跳组。")
        )

    if pvc is None:
        raise missing("未检出可信早搏。")
    if beat is not None:
        if not 1 <= beat <= len(groups):
            raise ValueError(f"--beat 的组编号须在 1 至 {len(groups)} 之间。")
        pvc = groups[beat - 1]
        reason = beats.rejection(pvc, beats.baseline(groups))
        if reason:
            raise ValueError(reason)
        sinus = beats.normal(groups, pvc)
    if sinus is None:
        raise missing("未找到正常心跳。模型需要同时有早搏和正常心跳。")
    return pvc, sinus


def sites(prob: np.ndarray) -> list[dict]:
    """按联合概率排序，只标记累计首次达到八成的最短前缀。"""
    count = len(region(prob))
    return [
        {
            "name": NAMES[DETAILED[i]],
            "side": "左" if i < 5 else "右",
            "probability": float(prob[i]),
            "candidate": rank < count,
        }
        for rank, i in enumerate(np.argsort(-prob, kind="stable"))
    ]


def report(record: Recording, beat: int | None) -> dict:
    """用研究流程选拍并推断，导出波形、概率和不下结论的原因。"""
    # 只移动二进制小数点，把峰值放到 [512, 1024)，避免换单位后能量平方溢出或下溢。
    # 两种输入只用归一波形和幅度比，训练时记录的绝对幅度不参与单人推断。
    exponent = int(np.frexp(np.abs(record.signal).max())[1])
    result = beats.segment(np.ldexp(record.signal, 10 - exponent), record.fs)
    groups = result.groups
    pvc, sinus = select(groups, beat)
    pair = result.windows(pvc, sinus)
    params = bundle.verify()
    prob = origin.probabilities([pair])[0]
    left = float(prob[:5].sum())
    p, s = pair.short[:8], pair.short[8:]
    ratio = float(fraction(p[None].astype(float))[0])
    v2 = float(expit(params["intercept"] + params["slope"] * ratio))
    warnings = [
        "仅供研究和教学，不能用于诊断。",
        CALIBRATION_WARNING,
        "模型假定起点属于这 11 个部位，其他起点也会得到一份名单。",
    ]
    if record.simulated:
        warnings.insert(1, "这是模拟数据。")
    if record.duration_warning:
        warnings.append(record.duration_warning)
    if beat is not None:
        warnings.append("本次由人工选择早搏。交叉验证没有包含人工改选的情况。")
    numbers = {id(g): i for i, g in enumerate(groups, 1)}
    return {
        "version": 2,
        "model": {"name": origin.MODEL.name, "sha256": origin.SHA256},
        "evidence": origin.evidence() if beat is None else None,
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
            "sinus": numbers[id(sinus)],
        },
        "left": left,
        "v2": {"ratio": ratio, "left": v2},
        "sites": sites(prob),
        "abstain": "左右两侧的概率都低于八成" if max(left, 1 - left) < 0.8 else None,
        "leads": {
            "names": [LEADS[i] for i in INDEPENDENT],
            "ms": list(range(-88, 112, 5)),
            "pvc": p.tolist(),
            "sinus": s.tolist(),
        },
        "matches": origin.illustrations(p, prob),
    }
