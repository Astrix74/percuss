"""检查物理验收如何决定是否继续和是否输入正常心跳。"""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from checks.comparison import sinus_directions


def test_directions() -> None:
    """五个导联分别按 QRS 净面积判断，零面积和窗口外的符号不应算作命中。"""
    waves = np.full((4, 8, 40), -10.0)
    waves[:, :, 2:26] = 1.0
    waves[:, 2, 2:26] = -1.0
    waves[0, 0, 2:26] = 0
    waves[:2, 6, 2:26] = -1
    waves[:3, 2, 2:26] = 1
    assert sinus_directions(waves) == {
        "sinus_I": 0.75,
        "sinus_II": 1.0,
        "sinus_V5": 0.5,
        "sinus_V6": 1.0,
        "sinus_V1": 0.25,
    }


@pytest.mark.parametrize(
    ("failures", "eligible", "use_sinus"),
    [
        ((), True, True),
        (("rv_up",), False, True),
        (("volume",), False, True),
        (("sinus_V1",), True, False),
        (("sinus_width",), True, False),
        (("sinus_corr",), True, False),
        (("right_pvc_corr",), False, True),
        (("left_pvc_width",), True, True),
        (("right_pvc_width", "sinus_width"), True, False),
        (("right_pvc_width", "left_pvc_width", "sinus_V1"), True, False),
        (("left_pvc_corr", "right_pvc_width", "sinus_corr"), False, False),
    ],
)
def test_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failures: tuple[str, ...],
    eligible: bool,
    use_sinus: bool,
) -> None:
    """分别核对全项通过、允许继续和主模型输入，宽度超限必须如实记为未通过。"""
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "checks"))
    check = importlib.import_module("check")
    fixed = {
        "sphere": 0,
        "volume": 0,
        "rotation": 0,
        "rv_down": 1,
        "rv_up": 1,
        "lcc": 1,
        "apex": 1,
        "left": 1,
        "right": 1,
    }
    values = {f"sinus_{name}": 0.75 for name, _, _ in check.SINUS_LEADS}
    for key in check.GROUPS:
        values[key + "_corr"] = 1.0
        values[key + "_width"] = 0.0
    for failure in failures:
        if failure in fixed:
            fixed[failure] = 1 if failure == "volume" else 0
        else:
            values[failure] = 13 if failure.endswith("width") else 0
    splits = SimpleNamespace(
        ids=np.arange(80), excluded={"708534", "793530", "852429", "907714"}
    )
    monkeypatch.setattr(check, "prepare_models", lambda *a: None)
    monkeypatch.setattr(check, "read_pilot", lambda *a: splits)
    monkeypatch.setattr(check, "sheets", lambda *a: None)
    monkeypatch.setattr(check, "physical", lambda *a: fixed.copy())
    monkeypatch.setattr(check, "cohort", lambda *a: values.copy())
    assert check.physics(tmp_path, tmp_path, 1, {}) is (not failures)
    record = json.loads((tmp_path / "check/physics.json").read_text())
    assert record["passed"] is (not failures)
    assert sum(not row["passed"] for row in record["checks"]) == len(failures)
    for row in record["checks"]:
        if row["name"].endswith("宽度差"):
            assert row["limit"] == 12
    assert record["eligible"] is eligible and record["use_sinus"] is use_sinus


def test_window_is_descriptive_only(tmp_path: Path) -> None:
    """两个方向窗一过一败时，只能由能量对齐窗决定是否通过。"""
    from checks.report import Check, report

    row = Check("右室流出道 V1 向下", 0.91, "≥", 0.90, "%", old_window=0.75)
    assert report("physics", tmp_path, [row])
    assert "75.00%" in (tmp_path / "check/physics.json").read_text()
    assert not Check("右室流出道 V1 向下", 0.75, "≥", 0.90, "%", old_window=0.91).passed
