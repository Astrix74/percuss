"""外部文件版协议的类别顺序、输入格式和训练声明。"""

from percuss.anatomy.sites import DETAILED, NAMES

PROTOCOL = "percuss-bench-v2"
CLASSES = {
    "side": ("left", "right"),
    "site11": tuple(NAMES[i] for i in DETAILED),
    "site15": NAMES,
    "patch48": tuple(map(str, range(48))),
}
DATASETS = ("demo", "simulation", "otva")
HEADER = {
    "protocol",
    "task",
    "input_sha256",
    "model",
    "version",
    "training",
    "clinical_use",
    "kind",
}


def validate_header(header: dict, task: str, digest: str) -> None:
    """拒绝异卷和互相矛盾的声明。训练来源仅由参测方自报。"""
    if (
        set(header) != HEADER
        or header["protocol"] != PROTOCOL
        or header["task"] != task
        or header["input_sha256"] != digest
    ):
        raise ValueError("答卷头缺字段、版本不同或与本卷不匹配")
    for key in ("model", "version"):
        value = header[key]
        if (
            not isinstance(value, str)
            or not value.strip()
            or not value.isprintable()
            or len(value) > 128
        ):
            raise ValueError("模型名称和版本必须是可打印的非空短文本")
    if header["kind"] not in ("label", "probability"):
        raise ValueError("kind 只支持 label 或 probability")
    track = header["training"]
    uses = header["clinical_use"]
    if (
        track not in ("fixed", "simulation", "real", "hybrid")
        or not isinstance(uses, list)
        or not all(u in ("fit", "selection", "calibration") for u in uses)
        or len(set(uses)) != len(uses)
    ):
        raise ValueError("训练来源或真人资料用途无效")
    if ("fit" in uses) != (track in ("real", "hybrid")):
        raise ValueError("训练来源和真人拟合声明不一致")
