"""隔离运行第二份从原始资料开始的实现，待其结束后才比较汇总。"""

import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from checks.transfer_lock import RAW, ROOT, save


@dataclass
class Compare:
    """保留不一致字段名及最大绝对差，不输出临床个体。"""

    errors: list[str] = field(default_factory=list)
    maximum: float = 0.0
    total: int = 0

    def exact(self, name: str, expected: object, observed: object) -> None:
        """核对摘要和整数。"""
        self.total += 1
        if expected != observed or type(expected) is not type(observed):
            self.errors.append(name)

    def number(self, name: str, expected: float, observed: float) -> None:
        """区间和损失用事先指定的绝对容差。"""
        self.total += 1
        delta = abs(expected - observed)
        if not math.isfinite(delta) or delta > 1e-6:
            self.errors.append(name)
        if math.isfinite(delta):
            self.maximum = max(self.maximum, delta)


def compare_results(old: dict, pre: dict, new: dict) -> Compare:
    """对照原分析的计数、预处理摘要、各构成下的三项损失和区间。"""
    audit = Compare()
    check = new["scores"]
    met = old["metrics"]["otva"]
    official = met["v2"]
    for key, k in [("X", "clinical_x_sha256"), ("y", "clinical_y_sha256")]:
        audit.exact(key, pre[k], new["fingerprints"][key])
    for key, val in {
        "n": official["total"],
        "answered": official["answered"],
        "top1": official["correct"],
        "top3": round(official["total"] * official["top3"]),
        "covered": round(official["total"] * official["coverage80"]),
        "conditional_top1": met["known_side_correct"],
        "side_hit": met["side_from_site_correct"],
        "zero_true": met["zero_true"],
        "zero_side": met["zero_side"],
    }.items():
        audit.exact(key, val, check[key])
    for key, primary in [
        ("v2", "log_loss"),
        ("length", "size80"),
        ("mass", "claimed80"),
    ]:
        audit.number(key, official[primary], check[key])
    for row, (site, values) in zip(
        new["sites"], official["per_class"].items(), strict=True
    ):
        audit.exact(site, site, row["site"])
        audit.exact(site + "_n", values["total"], row["n"])
        audit.exact(site + "_hits", values["correct"], row["top1"])
    for target in ("observed", "uniform", "midpoint", "development", "left", "right"):
        main = old["standardized"]["clinical" if target == "observed" else target]
        for fieldname in ("T", "S", "W"):
            for k, b in [
                ("estimate", "mean"),
                ("se", "se"),
                ("lo", "low"),
                ("hi", "high"),
            ]:
                audit.number(
                    f"{target}_{fieldname}_{k}",
                    main["clinical_" + fieldname][k],
                    new["intervals"][target][fieldname][b],
                )
    for key, alt in [("simulation", "uniform"), ("development", "development")]:
        for component in ("T", "S", "W"):
            audit.number(
                key + "_" + component,
                old["frequency_minus_model"]["clinical"][key]["clinical"][component],
                new["frequency_controls"][alt]["loss_minus_cnn"][component],
            )
    return audit


def main(folder: Path, private: Path) -> None:
    """只给复算程序四份原始输入，其余证据在子程序返回后打开。"""
    if (
        os.environ.get("PERCUSS_AUDIT") != "04-rebuild"
        or "skipped" in (folder / "acceptance.log").read_text()
    ):
        raise ValueError("隔离复算的合成测试尚未通过")
    output = private / "independent"
    command = [
        "-I",
        "-B",
        str(folder / "audit.py"),
        "--archive",
        str(RAW / "PVCVTRawECGData.zip"),
        "--labels",
        str(RAW / "Diagnosis.xlsx"),
        "--development",
        "study/pilot_patients.json",
        "--weights",
        str(ROOT / "private/01-partition/cnn.safetensors"),
        "--out",
        str(output),
    ]
    print("python", *command, flush=True)
    subprocess.run([sys.executable, *command], check=True)
    main = ROOT / "rounds/01-partition"
    result = json.loads((output / "results.json").read_text())
    checked = compare_results(
        json.loads((main / "results.json").read_text()),
        json.loads((main / "audit.json").read_text()),
        result,
    )
    save(
        folder / "comparison.json",
        {
            "checks": checked.total,
            "max_abs": checked.maximum,
            "errors": checked.errors,
            "flow": result["flow"],
            "scores": result["scores"],
            "audit": result["historical_gate"],
        },
    )
    if checked.errors:
        raise ValueError("独立重建与首轮结果存在差异")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
