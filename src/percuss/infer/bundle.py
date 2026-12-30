"""定位随包模型，验证冻结文件，供单人报告、外接比较与复算共用。"""

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from percuss.metrics.classification import SITE_MATRIX

if TYPE_CHECKING:
    from percuss.infer.calibrate import Calibration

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


def calibration() -> "Calibration":
    """读取随包模型的真人校准参数。"""
    from percuss.infer.calibrate import Calibration

    with np.load(MODEL / "calibration.npz") as z:
        return Calibration(
            float(z["intercept"]),
            float(z["slope"]),
            float(z["temperature"]),
            z["weights"],
        )


def calibrated(probability: np.ndarray) -> np.ndarray:
    """使用 v4 的校准参数，再将同部位分块的概率相加。"""
    return calibration().apply(probability) @ SITE_MATRIX
