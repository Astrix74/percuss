"""仅用 Python 标准库提交左右预测。输入试卷和输出路径是仅有的参数。"""

import hashlib
import json
import sys
from pathlib import Path


def classify(x: list[list[float]]) -> str | None:
    """教学示例，只看早搏 V3 的正负峰，无法测量时明确放弃。"""
    v3 = x[4]
    r = max(0, max(v3))
    s = max(0, -min(v3))
    if r + s == 0:
        return None
    return "left" if r >= s else "right"


def submit(inputs: Path, output: Path) -> None:
    """实际模型也只需读波形，题号原样带回，绝不读取评分依据。"""
    raw = inputs.read_bytes()
    manifest, *cases = raw.splitlines()
    task = json.loads(manifest)
    if task["protocol"] != "percuss-bench-v2" or task["task"] != "side":
        raise ValueError("该示例只支持 v2 的 side 任务")
    header = {
        "protocol": task["protocol"],
        "task": "side",
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "model": "v3-polarity",
        "version": "1",
        "training": "fixed",
        "clinical_use": [],
        "kind": "label",
    }
    with output.open("x", encoding="utf-8") as file:
        print(json.dumps(header), file=file)
        for line in cases:
            row = json.loads(line)
            answer = {"id": row["id"], "prediction": classify(row["x"])}
            print(json.dumps(answer, allow_nan=False), file=file)


if __name__ == "__main__":
    submit(Path(sys.argv[1]), Path(sys.argv[2]))
