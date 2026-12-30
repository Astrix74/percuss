"""独立复算交接测试，验证计数、摘要和数值不能互相抵消。"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from checks.transfer_rebuild import Compare


def test_audit_comparison() -> None:
    """比较器保留所有不一致，计数与文件摘要绝不按浮点近似。"""
    check = Compare()
    check.exact("count", 2, 3)
    check.exact("input", "abc", "ABC")
    check.number("within", 1.1, 1.10000001)
    check.number("bad", 2, 2.0000011)
    check.number("nan", 2, float("nan"))
    assert check.errors == ["count", "input", "bad", "nan"]
    assert check.total == 5
    assert check.maximum == pytest.approx(0.0000011)


def test_independent_reconstruction() -> None:
    """仅在绑定独立源码的审计轮次执行全量虚构病例，不读取临床输入。"""
    if os.environ.get("PERCUSS_AUDIT") != "04-rebuild":
        pytest.skip("没有指定独立验证轮次")
    script = Path("runs/sim-to-real/rounds/04-rebuild/test_audit.py")
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(script), "-v"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Ran 21 tests" in proc.stderr and proc.stderr.strip().endswith("OK")
