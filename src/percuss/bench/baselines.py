"""对照方法和外部模型一样只拿试卷，经同一文件接口交回答案。"""

from pathlib import Path

import numpy as np

from percuss.anatomy.sites import PATCH_LEFT
from percuss.bench import validate
from percuss.bench.exchange import create, encode, read_inputs
from percuss.bench.tasks import PROTOCOL, validate_header
from percuss.metrics.classification import SITE_MATRIX, detailed
from percuss.metrics.formulas import decision

FORMULAS = ("yoshida", "betensky", "he")
METHODS = ("uniform", *FORMULAS, "v2", "cnn", "cnn-calibrated", "fold-cnn")


def project(task: str, raw: np.ndarray) -> np.ndarray:
    """本地 CNN 先验证原分块，再按任务汇总。仅校正聚合后的浮点舍入。"""
    p = validate(raw, len(raw)).astype(float)
    if task == "side":
        values = np.column_stack((p[:, PATCH_LEFT].sum(1), p[:, ~PATCH_LEFT].sum(1)))
    elif task == "site11":
        values = detailed(p)
    elif task == "site15":
        values = p @ SITE_MATRIX
    elif task == "patch48":
        values = p
    else:
        raise ValueError("未知定位任务")
    if not np.isfinite(values).all():
        raise ValueError("分块概率不能投影到该任务")
    return values / values.sum(1, keepdims=True)


def clinical(name: str, task: str, x: np.ndarray) -> np.ndarray:
    """只在旧检验组演示已有方法，不把见过模拟题的网络拿来参加模拟考试。"""
    from scipy.special import expit

    from percuss.infer.bundle import MODEL, calibration, verify
    from percuss.infer.folds import predict
    from percuss.signal.prepare import fraction

    params = verify()
    if name == "v2":
        left = expit(
            params["intercept"] + params["slope"] * fraction(x[:, :8].astype(float))
        )
    else:
        outputs = [predict(MODEL / f"model-{i}.safetensors", x) for i in range(5)]
        p = np.stack(outputs, axis=1).mean(1, dtype=float)
        if name == "cnn-calibrated":
            p = calibration().apply(p)
        return project(task, p)
    return np.column_stack((left, 1 - left))


def baseline(inputs: Path, out: Path, name: str, *, runs: Path = Path("runs")) -> int:
    """生成一份带模型声明的完整答卷，无法判断时保留题号。"""
    if name not in METHODS:
        raise ValueError("未知对照，可用 " + ", ".join(METHODS))
    m, digest, ids, x = read_inputs(inputs)
    task, classes = m["task"], m["classes"]
    if task != "side" and name in (*FORMULAS, "v2"):
        raise ValueError("该方法只支持 side")
    header = {
        "protocol": PROTOCOL,
        "input_sha256": digest,
        "task": task,
        "model": name,
        "version": "1",
        "kind": "probability",
        "training": "fixed",
        "clinical_use": [],
    }
    if name in FORMULAS:
        header["kind"] = "label"
        predictions = decision(name, x)
    else:
        if name == "uniform":
            values = np.full((len(x), len(classes)), 1 / len(classes))
        elif name == "fold-cnn":
            if m["dataset"] != "simulation":
                raise ValueError("原五折 CNN 仅用于本折模拟卷")
            from percuss.bench.replay import predict_fold

            header.update(
                training="simulation",
                clinical_use=["selection"],
                version="layerspeed-v4",
            )
            values = project(task, predict_fold(runs, "cnn", m["fold"], x))
        else:
            if m["dataset"] != "otva":
                raise ValueError("随包模型仅限 otva 的事后分析，禁止用于模拟卷")
            if name == "v2":
                header.update(training="real", clinical_use=["fit"])
            else:
                uses = ["selection"]
                if name == "cnn-calibrated":
                    uses.append("calibration")
                header.update(
                    training="simulation", clinical_use=uses, version="layerspeed-v4"
                )
            values = clinical(name, task, x)
        predictions = [dict(zip(classes, row.tolist(), strict=True)) for row in values]
    validate_header(header, task, digest)
    answer = encode(header) + b"".join(
        encode({"id": i, "prediction": p})
        for i, p in zip(ids, predictions, strict=True)
    )
    create(out, answer)
    return len(ids)
