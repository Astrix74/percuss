"""试卷和答卷文件的边界。评分不读取病例、模型、波形或运行缓存。"""

import hashlib
import json
import math
import secrets
from pathlib import Path

import numpy as np

from percuss.bench.grading import grade, paired
from percuss.bench.tasks import CLASSES, DATASETS, PROTOCOL, validate_header


class FormatError(ValueError):
    """文件可以被读取，但不符合答卷的结构约定。"""


def encode(value: object) -> bytes:
    """使用统一的 UTF-8 换行，禁止输出非有限数。"""
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode()


def create(path: Path, content: bytes) -> None:
    """独占新建，拒绝原文件、符号链接和硬链接别名。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(content)
    except FileExistsError:
        raise ValueError("目标文件已存在，请另选输出路径") from None


def strict_object(pairs: list[tuple[str, object]]) -> dict:
    """标准 JSON 解码默认保留最后一个同名键，答卷拒绝这类歧义。"""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("重复的 JSON 键")
    return result


def decode(raw: bytes) -> dict:
    """只接受单个对象，不在错误中回显波形或诊断信息。"""
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=strict_object)
    except (ValueError, RecursionError):
        raise ValueError("格式错误或有重复的 JSON 键") from None
    if not isinstance(obj, dict):
        raise FormatError("应提供一个 JSON 对象")
    return obj


def numeric(value: object) -> bool:
    """布尔值与溢出的大整数均不能作为概率或坐标。"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and abs(value) <= 1e308
        and math.isfinite(value)
    )


def matrix(raw: object, shape: tuple[int, ...]) -> np.ndarray:
    """在类型转换前排除布尔、字符串与不规则数组。"""
    a = np.asarray(raw, dtype=object)
    if a.shape != shape or not all(map(numeric, a.flat)):
        raise ValueError("数值数组形状或内容不符合协议")
    return a.astype(float)


def check_manifest(m: dict) -> None:
    """任务、数据源与固定类别顺序必须一致，只有模拟题提供分块。"""
    task = m.get("task")
    ds = m.get("dataset")
    if (
        m.get("protocol") != PROTOCOL
        or not isinstance(task, str)
        or task not in CLASSES
        or ds not in DATASETS
    ):
        raise ValueError("试卷版本、数据集或任务不支持")
    if (
        m.get("classes") != list(CLASSES[task])
        or type(m.get("size")) is not int
        or m["size"] < 1
    ):
        raise ValueError("试卷类别或题数错误")
    fold = m.get("fold")
    if (ds == "simulation" and (type(fold) is not int or fold not in range(5))) or (
        ds != "simulation" and fold is not None
    ):
        raise ValueError("试卷折号无效")
    if task == "patch48":
        if ds == "otva":
            raise ValueError("真人缺少分块真值")
        matrix(m.get("centers"), (48, 3))


def export_files(
    out: Path, manifest: dict, x: np.ndarray, truth: list[dict], counts: dict
) -> None:
    """写入随机题号和乱序波形，本地单独保存标准答案及分母。"""
    check_manifest(manifest)
    if (
        x.shape != (len(truth), 16, 40)
        or len(truth) != manifest["size"]
        or not np.isfinite(x).all()
    ):
        raise ValueError("波形或题目数量错误")
    order = list(range(len(truth)))
    secrets.SystemRandom().shuffle(order)
    answers = {}
    content = bytearray(encode(manifest))
    for i in order:
        code = secrets.token_hex(12)
        content.extend(encode({"id": code, "x": x[i].tolist()}))
        answers[code] = truth[i]
    key = {
        "manifest": manifest,
        "input_sha256": hashlib.sha256(content).hexdigest(),
        "counts": counts,
        "answers": answers,
    }
    packed = encode({"key": key, "sha256": hashlib.sha256(encode(key)).hexdigest()})
    if out.exists():
        raise ValueError("请为新试卷选择尚不存在的目录")
    out.mkdir(mode=0o700, parents=True)
    create(out / "private/key.json", packed)
    create(out / "inputs.jsonl", bytes(content))


def read_inputs(path: Path) -> tuple[dict, str, list[str], np.ndarray]:
    """参测端仅读取试卷。波形按原单精度恢复，摘要使用原始字节。"""
    raw = path.read_bytes()
    rows = raw.splitlines()
    if not rows:
        raise ValueError("缺少试卷头")
    m = decode(rows[0])
    check_manifest(m)
    ids = []
    waves = []
    for line in rows[1:]:
        row = decode(line)
        if set(row) != {"id", "x"} or not isinstance(row["id"], str):
            raise ValueError("输入行格式错误")
        ids.append(row["id"])
        waves.append(matrix(row["x"], (16, 40)))
    if len(ids) != m["size"] or len(set(ids)) != len(ids):
        raise ValueError("输入题号或题数错误")
    x = np.asarray(waves, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("波形超出有限范围")
    return m, hashlib.sha256(raw).hexdigest(), ids, x


def read_key(path: Path) -> dict:
    """检查本地评分依据的完整性。摘要只检测意外修改，不代表签名。"""
    envelope = decode(path.read_bytes())
    key = envelope.get("key")
    if not isinstance(key, dict) or hashlib.sha256(
        encode(key)
    ).hexdigest() != envelope.get("sha256"):
        raise ValueError("评分依据校验失败")
    m = key.get("manifest")
    if not isinstance(m, dict):
        raise FormatError("评分依据缺少试卷信息")
    check_manifest(m)
    answers = key.get("answers")
    if not isinstance(answers, dict) or len(answers) != m["size"]:
        raise ValueError("标准答案数量错误")
    for row in answers.values():
        if (
            not isinstance(row, dict)
            or row.get("label") not in m["classes"]
            or type(row.get("group")) is not int
        ):
            raise ValueError("标准答案格式错误")
        if m["task"] == "patch48":
            matrix(row.get("position"), (3,))
    return key


def submission(path: Path, key: dict) -> tuple[dict, np.ndarray]:
    """按本地答案顺序对齐。显式弃答用全零行传给评分器。"""
    classes = key["manifest"]["classes"]
    index = {code: i for i, code in enumerate(key["answers"])}
    p = np.zeros((len(index), len(classes)))
    with path.open("rb") as stream:
        header = decode(stream.readline())
        validate_header(header, key["manifest"]["task"], key["input_sha256"])
        for n, raw in enumerate(stream, 2):
            row = decode(raw)
            code = row.get("id")
            if (
                set(row) != {"id", "prediction"}
                or not isinstance(code, str)
                or code not in index
            ):
                raise ValueError(f"第 {n} 行字段错误、重复题号或题号不在本卷")
            j = index.pop(code)
            value = row["prediction"]
            if value is None:
                continue
            if header["kind"] == "label":
                if value not in classes:
                    raise ValueError(f"第 {n} 行类别无效")
                p[j, classes.index(value)] = 1
            else:
                if not isinstance(value, dict) or set(value) != set(classes):
                    raise ValueError(f"第 {n} 行必须提供所有类别的概率")
                v = [value[k] for k in classes]
                if (
                    not all(numeric(x) and 0 <= x <= 1 for x in v)
                    or not 1 - 1e-6 <= math.fsum(v) <= 1 + 1e-6
                ):
                    raise ValueError(f"第 {n} 行概率范围或总和不合法")
                p[j] = np.array(v) / math.fsum(v)
    if index:
        raise ValueError(f"漏答 {len(index)} 题，放弃时请显式写 null")
    return header, p


def evaluate(key_path: Path, predictions: Path, against: Path | None = None) -> dict:
    """评分完全独立于模型，可选同条件配对比较。只返回汇总。"""
    key = read_key(key_path)
    m = key["manifest"]
    task = m["task"]
    answers = list(key["answers"].values())
    y = np.array([m["classes"].index(row["label"]) for row in answers])
    groups = np.array([row["group"] for row in answers])
    positions = (
        np.array([row["position"] for row in answers]) if task == "patch48" else None
    )
    header, p = submission(predictions, key)
    metrics = grade(
        task,
        y,
        p,
        probability=header["kind"] == "probability",
        centers=np.array(m["centers"]) if positions is not None else None,
        positions=positions,
    )
    result = {
        "submission": header,
        "dataset": m["dataset"],
        "fold": m["fold"],
        "counts": key["counts"],
        "groups": len(np.unique(groups)),
        "metrics": metrics,
    }
    if against is not None:
        other, q = submission(against, key)
        if header["training"] != other["training"] or set(
            header["clinical_use"]
        ) != set(other["clinical_use"]):
            raise ValueError("配对比较要求训练来源和真人用途相同")
        result["against"] = other
        result["difference"] = paired(task, y, p, q, groups)
    return result
