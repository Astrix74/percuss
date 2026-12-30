"""校验并运行单人模型，从五个首选部位各找一拍模拟波形作示意。"""

import hashlib
import json
from pathlib import Path

import numpy as np

from percuss.anatomy.sites import DETAILED, NAMES, PATCH_SITE
from percuss.infer import bundle
from percuss.infer.ensemble import replay
from percuss.infer.locate import similarity
from percuss.infer.waves import Waves
from percuss.signal.beats import Windows

MODEL = Path(__file__).with_name("origin-v5")
SHA256 = {
    "model.json": "328407dfd8deb38981ca58feb19ee73fb36322e8c30c7de7964df6b087384d58",
    "per-beat/settings.json": "7ad4d95e5278ef28476d99d2959091435026f926ffa05d5f3002fb9367051f6b",
    "per-beat/weights.safetensors": "5ca6777a90729554efd59eb1dea33dfcbad3bfa2b7f7213962de1a5e657cc215",
    "transfer/settings.json": "36e8dd3b7b875154679e7cd2f2d77516d4b1b1efbffdc365c84b64cff58cecc0",
    "transfer/weights.safetensors": "d12699a70765a16663dbe4fbf5944b93ddf9c3a7bc9205e8b96e1b9389e4ea29",
}


def verify() -> None:
    """读取模型清单前，按发布时的清单核对所有文件。"""
    for name, expected in SHA256.items():
        try:
            with (MODEL / name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError:
            actual = None
        if actual != expected:
            raise RuntimeError(f"模型文件 {name} 校验失败，请重新安装。")


def evidence() -> dict:
    """读取本次已校验的随包交叉验证汇总，供两个报告出口共用。"""
    return json.loads((MODEL / "model.json").read_text(encoding="utf-8"))["evidence"]


def probabilities(pairs: list[Windows]) -> np.ndarray:
    """分别用逐拍长窗和双拍短窗计算十一种起点的联合概率。"""
    verify()
    return replay(
        MODEL,
        {
            "per-beat": Waves.multiple(pairs).relative(),
            "transfer": Waves.single(np.stack([pair.short for pair in pairs])),
        },
    )


def illustrations(pvc: np.ndarray, probability: np.ndarray) -> list[dict]:
    """对每个入选部位遍历所属的全部分块，取相关最高的模拟早搏。"""
    with np.load(bundle.MODEL / "calibration.npz", allow_pickle=False) as source:
        examples = source["examples"]
    scores = similarity(pvc, examples)[0]
    matches = []
    for site in DETAILED[np.argsort(-probability, kind="stable")[:5]]:
        patches = np.flatnonzero(PATCH_SITE == site)
        i, j = np.unravel_index(scores[patches].argmax(), scores[patches].shape)
        patch = patches[i]
        matches.append(
            {
                "site": NAMES[site],
                "correlation": float(scores[patch, j]),
                "wave": examples[patch, j].tolist(),
            }
        )
    return matches
