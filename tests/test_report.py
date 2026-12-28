"""只用模拟波形核对离线报告的内容、安全转义和文件大小。"""

import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from checks.reference import waveform
from percuss import viewer
from percuss.cli import app
from percuss.physics.activation import Tissue

PACKAGE = Path(viewer.__file__).parent
EXAMPLE = PACKAGE / "simulated-outflow.csv"


def test_activation_midpoint() -> None:
    """只给左臂一个节点的权重，I 导联升到一半时应正好轮到该节点变色。"""
    weights = np.zeros((9, 1))
    weights[1, 0] = 1
    activation = np.array([50.0])
    lead = waveform(weights, activation, Tissue().slope)[0]
    midpoint = np.interp(
        lead.max() / 2, lead[: lead.argmax() + 1], np.arange(lead.argmax() + 1)
    )
    assert abs(midpoint - activation[0]) <= 1


def embedded(page: str, key: str) -> str:
    """按浏览器的脚本闭合标记截取数据，过早闭合会使 JSON 不完整。"""
    return page.split(f'<script type="application/json" id="{key}">')[1].split(
        "</script>"
    )[0]


def test_offline_pair(tmp_path: Path) -> None:
    """网页与同名 JSON 应是同一份结果，特殊文件名不会进入脚本或页面。"""
    path = tmp_path / '模拟 <script>"&.csv'
    path.write_bytes(EXAMPLE.read_bytes())
    out = tmp_path / "病例 1.html"
    result = CliRunner().invoke(app, ["locate", str(path), "--out", str(out)])
    assert result.exit_code == 0 and out.is_file()
    page = out.read_text()
    assert json.loads(embedded(page, "report")) == json.loads(
        out.with_suffix(".json").read_text()
    )
    warning = "左侧概率按左侧约占两成的病人校准，左侧更常见的人群可能不准。"
    assert warning in result.stderr
    warnings = json.loads(embedded(page, "report"))["record"]["warnings"]
    assert warnings[0] == "仅供研究和教学，不能用于诊断。"
    assert warning in warnings
    assert path.name not in page
    assert "default-src 'none'" in page and "connect-src 'none'" in page
    assert "unsafe-inline" not in page
    assert (
        sum(f.stat().st_size for f in viewer.MODEL.iterdir())
        + EXAMPLE.stat().st_size
        + out.stat().st_size
        < 20_000_000
    )


def test_script_escape() -> None:
    """结束标签、引号、连接符和换行分隔符只能作为 JSON 字符串读回。"""
    payload = {"message": '</script><script>window.escaped=true</script>"&\u2028\u2029'}
    page = viewer.html(json.dumps(payload, ensure_ascii=False))
    encoded = embedded(page, "report")
    assert json.loads(encoded) == payload
    assert not set("<>&\u2028\u2029").intersection(encoded)
    assert "window.escaped=true" not in page.replace(encoded, "")
