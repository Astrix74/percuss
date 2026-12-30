"""只用模拟波形核对离线报告的内容、安全转义和文件大小。"""

import json
import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from percuss.cli import app
from percuss.infer import origin
from percuss.infer.bundle import MODEL
from percuss.viewer import output as viewer
from percuss.viewer.prediction import CALIBRATION_WARNING

PACKAGE = Path(viewer.__file__).parent
EXAMPLE = PACKAGE / "simulated-outflow.csv"


def test_inference_only(tmp_path: Path) -> None:
    """在没有预先导入测试模块的新进程中执行定位，确认没有载入训练代码。"""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from typer.testing import CliRunner
from percuss.cli import app

result = CliRunner().invoke(app, ["locate", sys.argv[1]])
assert result.exit_code == 0
for name in ("sklearn", "percuss.learn", "percuss.infer.network", "percuss.infer.training"):
    assert name not in sys.modules, name
""",
            str(EXAMPLE),
        ],
        cwd=tmp_path,
        check=True,
    )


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
        sum(f.stat().st_size for f in MODEL.iterdir())
        + sum(f.stat().st_size for f in origin.MODEL.rglob("*") if f.is_file())
        + EXAMPLE.stat().st_size
        + out.stat().st_size
        < 40_000_000
    )


def test_script_escape() -> None:
    """结束标签、引号、连接符和换行分隔符只能作为 JSON 字符串读回。"""
    payload = {"message": '</script><script>window.escaped=true</script>"&\u2028\u2029'}
    page = viewer.html(json.dumps(payload, ensure_ascii=False))
    encoded = embedded(page, "report")
    assert json.loads(encoded) == payload
    assert not set("<>&\u2028\u2029").intersection(encoded)
    assert "window.escaped=true" not in page.replace(encoded, "")


def test_locate_terminal(tmp_path: Path) -> None:
    """核对两类心跳、判断、候选与文件路径，并区分结论和提示。"""
    out = tmp_path / "试算.html"
    result = CliRunner().invoke(app, ["locate", str(EXAMPLE), "--out", str(out)])
    assert result.exit_code == 0
    assert viewer.percent(0.03125) == "3.1%"
    assert viewer.percent(0.0625) == "6.3%"
    data = json.loads(out.with_suffix(".json").read_text())
    assert "模拟数据" in result.stdout and "更可能在右侧" in result.stdout
    for kind in ("pvc", "sinus"):
        g = data["record"]["groups"][data["record"][kind] - 1]
        assert (
            f"第 {g['number']} 组，{g['count']} 次，宽度 {g['width']} ms"
            in result.stdout
        )
    for literal in (
        "0.3%",
        "V2",
        "11.3%",
        "右室流出道游离壁",
        "20.4%",
        "肺动脉瓣前窦",
        "20.2%",
        "肺动脉瓣右窦",
        "21.2%",
        "约 204 人",
        "约 197 人",
        "85.8%",
        "4.3 个部位",
        "五次交叉验证",
        "不能直接比较",
        str(out),
        str(out.with_suffix(".json")),
    ):
        assert literal in result.stdout
    assert "不能用于诊断" in result.stderr and CALIBRATION_WARNING in result.stderr
    assert "终考" not in result.output + str(data["record"]["warnings"])
    data.update(abstain="左右两侧的概率都低于八成", left=0.49)
    summary = viewer.conclusion(data)
    assert "名单只供查看" in summary and "更可能" not in summary
    assert "约 30 人中，约 24 人判对" in summary


def test_reference_numbers() -> None:
    """文件内的参考数字须与已登记的随包流程汇总相同。"""
    source = json.loads(Path("docs/research/origin-network.json").read_text())
    evidence = origin.evidence()
    assert all(evidence[k] == v for k, v in source["report_counts"]["package"].items())
    assert all(
        evidence[k] == source[k]
        for k in ("patients", "left", "right", "named", "repeats")
    )
    assert evidence["v2_correct"] == 215


def test_report_alias(tmp_path: Path) -> None:
    """两个输出互为硬链接时不许互相覆盖。"""
    target = tmp_path / "x.html"
    target.write_text("保留")
    target.with_suffix(".json").hardlink_to(target)
    result = CliRunner().invoke(app, ["locate", str(EXAMPLE), "--out", str(target)])
    assert result.exit_code == 2 and target.read_text() == "保留"


def test_scope(tmp_path: Path) -> None:
    """手动选拍时不引用自动选拍的成绩。"""
    page = tmp_path / "r.html"
    result = CliRunner().invoke(app, ["locate", str(EXAMPLE), "--out", str(page)])
    assert result.exit_code == 0
    data = json.loads(page.with_suffix(".json").read_text())
    data["abstain"] = None
    data["record"]["manual"] = True
    assert "五次交叉验证" not in viewer.conclusion(data)
