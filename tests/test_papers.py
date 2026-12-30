"""用合成波形独立核对两条文献公式、配对比较与缺测处理。"""

import numpy as np
import pytest

from checks.clinical.literature import compare
from percuss.metrics.formulas import rules


def test_rules() -> None:
    """两条规则等号都判左，V3 移行要求 V1 和 V2 都没有先移行。"""
    x = np.zeros((4, 16, 40))
    # 早搏 V2 的 R/(R+S)=3/10，正常拍=1/2。V2S/V3R=7/(14/3)。
    x[:, 3, :2] = [3, -7]
    x[:, 4, :2] = [14 / 3, -2]
    x[:, 11, :2] = [2, -2]
    x[1, 2, 0] = 1
    x[2, 3, 1] = -8
    x[3, 4, 0] = x[3, 11, 0] = 0
    index, ratio, v3 = rules(x)
    assert np.allclose(index[:2], 1.5) and np.allclose(ratio[:2], 0.6)
    assert v3.tolist() == [True, False, True, False]
    assert index[2] > 1.5 and ratio[2] < 0.6
    assert np.isnan(index[3]) and np.isnan(ratio[3])


def test_paired_papers() -> None:
    """配对先排除分母为零者，AUC 并列一半，阈值等号判左。"""
    y = np.array([True, False, False, True, True])
    p = np.array([0.5, 0.8, 0.1, 0.9, 0.9])
    score = np.array([0.6, 0.6, 0.2, 0.1, np.nan])
    result = compare(y, p, score, 0.6)
    assert result["missing"] == 1 and result["left"] == result["right"] == 2
    assert result["rule"]["left_correct"] == 1
    assert result["rule"]["right_correct"] == 1
    assert result["rule"]["auc"] == pytest.approx(0.375)
    assert result["model_only"] == 1 and result["rule_only"] == 0
    assert result["difference"] == pytest.approx(0.25)
    assert result["ci95"] == pytest.approx([0, 0.5])
    assert compare(y, p, score, 0.6) == result
    single = compare(y[:1], p[:1], score[:1], 0.6)
    assert single["ci95"] is None and single["rule"]["auc"] is None
    empty = compare(y[-1:], p[-1:], score[-1:], 0.6)
    assert empty["model"]["accuracy"] is None and empty["missing"] == 1


def test_svm_input() -> None:
    """在已知 QRS 起止的斜坡上核对导联重建、缩放与插值。"""
    from checks.clinical.literature import features, training_indices

    wave = np.zeros((1, 8, 40))
    wave[0, 0, 10:20] = np.arange(10)
    wave[0, 0, 20:] = 9
    f = features(wave).reshape(12, 10)
    np.testing.assert_allclose(f[0], np.linspace(0, 1, 10))
    np.testing.assert_allclose(f[2], -f[0])
    np.testing.assert_allclose(f[3], -f[0] / 2)
    np.testing.assert_allclose(features(12 * wave), f.reshape(1, 120))
    with pytest.raises(ValueError):
        features(wave * 0)
    for g in (None, 0, 1, 2, 3):
        ind = training_indices(g)
        assert len(set(ind)) == 192
        assert len(set(ind % 20)) == (16 if g is None else 4)
        assert np.bincount(ind // 20 % 26).tolist() == [16] * 12


def test_research_record() -> None:
    """不下载心电图，独立复核固定方案、样本口径和汇总算术。"""
    import hashlib
    from pathlib import Path

    from checks.clinical.literature import SEED, reference

    report = reference(True)
    assert report["analysis"] == "post-hoc" and report["seed"] == SEED
    assert set(report["protocols"]) == {"comparison-plan", "svm-plan"}
    for name, digest in report["protocols"].items():
        raw = Path(f"docs/research/{name}.md").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
    controls = reference(False)
    assert set(controls["comparisons"]) == {"Yoshida", "Betensky", "Betensky_V3"}
    assert set(controls["protocols"]) == {"comparison-plan"}
    data = report["comparisons"]
    small = [f"SVM_4_{i}" for i in range(1, 5)]
    assert set(data) == {*controls["comparisons"], "SVM_16", *small}
    for name, pair in data.items():
        left, right = pair["left"], pair["right"]
        assert (left, right) == ((16, 59) if name == "Betensky_V3" else (52, 182))
        assert pair["missing"] == 0
        totals = []
        for key in ("model", "rule"):
            score = pair[key]
            a, b = score["left_correct"], score["right_correct"]
            assert score["accuracy"] == pytest.approx((a + b) / (left + right))
            assert score["sensitivity"] == pytest.approx(a / left)
            assert score["specificity"] == pytest.approx(b / right)
            assert score["balanced"] == pytest.approx((a / left + b / right) / 2)
            totals.append(a + b)
        assert totals[0] - totals[1] == pair["model_only"] - pair["rule_only"]
        delta = pair["model"]["balanced"] - pair["rule"]["balanced"]
        assert pair["difference"] == pytest.approx(delta)
        assert pair["ci95"][0] <= delta <= pair["ci95"][1]
    assert report["mean_four"] == pytest.approx(
        sum(data[k]["rule"]["balanced"] for k in small) / 4
    )
