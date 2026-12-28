"""核对终考模型及 V2 对照的文件，组合单人报告所需的数据。"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from percuss.anatomy.sites import DETAILED, NAMES, PATCH_SITE
from percuss.infer.locate import Answer, locate, region
from percuss.metrics.classification import SITE_MATRIX, detailed, side
from percuss.signal import beats
from percuss.signal.prepare import INDEPENDENT, LEADS, fraction
from percuss.viewer.record import Recording

CALIBRATION_WARNING = "左侧概率按左侧约占两成的病人校准，左侧更常见的人群可能不准。"
MODEL = Path(__file__).with_name("layerspeed-v4")
# 前六项逐一对应 study/frozen.json 的 run_sha256。V2 系数另由试验组重算。
SHA256 = {
    "model-0.safetensors": "d314014a85443f011a43a97b125ff9253d69212c6ffa06e78718713ffa2b83e1",
    "model-1.safetensors": "3495d6ee51c126c1e88f56a88670e2c6873382628079c97ff90480e4965e4134",
    "model-2.safetensors": "49aa82096a281ee4a6a4d41c61cd1ac9af1fa1a87294c0afe6991e959d527fb2",
    "model-3.safetensors": "74b9979fbb67a9f9add9f540e4ed719367188f75fcaee9cd6029cbbb1a6f3127",
    "model-4.safetensors": "0ae5a559917bd2ae1270031750bac0e58431ad85e1a121754df9e4cf5bfcd527",
    "calibration.npz": "9ec5c54d5b67384370934b480a51efa134fa8b7774fcb30e7dd708a5166b430d",
    "v2.json": "7310c15ed87b7e8557007b5da7fe7625e4b8a17839961c9ff184e122db2e2a39",
}


class NoEctopic(Exception):
    """自动分拍没有找到可信早搏时，停止定位并保留各组摘要。"""


def html(payload: str) -> str:
    """只在数据节点嵌入 JSON，避免输入中的结束标签提前闭合脚本。"""
    escapes = {ord(c): f"\\u{ord(c):04x}" for c in "<>&\u2028\u2029"}
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    return template.replace("__PERCUSS_REPORT__", payload.translate(escapes))


def verify() -> dict:
    """每份报告都核对全部文件，再从已核对的模型包读取 V2 系数。"""
    for name, expected in SHA256.items():
        try:
            with (MODEL / name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError:
            actual = None
        if actual != expected:
            raise RuntimeError(f"模型文件 {name} 校验失败，请重新安装。")
    return json.loads((MODEL / "v2.json").read_text(encoding="utf-8"))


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
    """保留全部部位的概率，只在终考有细分记录的十一类里选候选。"""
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
    params = verify()
    p = pvc.beat("ectopic")
    s = sinus.beat("sinus") if sinus else None
    answer = locate(MODEL, p, s)
    ratio = float(fraction(p.signal[None].astype(float))[0])
    v2 = float(expit(params["intercept"] + params["slope"] * ratio))
    rows, outside = sites(answer)
    warnings = [
        CALIBRATION_WARNING,
        "仅供研究和教学，不能用于诊断。",
        "候选名单假定起点属于终考评分的 11 个部位。其余四类的合计概率未经检验。",
    ]
    if record.simulated:
        warnings.insert(0, "这是模拟数据。")
    if record.duration_warning:
        warnings.append(record.duration_warning)
    if beat is not None:
        warnings.append("本次由人工选择早搏。终考没有检验人工改选的结果。")
    if s is None:
        warnings.append("未找到正常心跳。终考主要评分不含这种情况。")
    numbers = {id(g): i for i, g in enumerate(groups, 1)}
    return {
        "version": 1,
        "model": {"name": MODEL.name, "sha256": SHA256},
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
