"""核对随包报告的人数、名单和最终网络的保存与重训。"""

from pathlib import Path

import numpy as np
import pytest

from checks.origin.scores import list_counts, report_counts, side_rates, site_counts
from percuss.infer.waves import Waves
from percuss.learn.data import Labels


def test_separation() -> None:
    """三处各十人。两对跨侧全排对，同右首轮五十对排对、五十对并列，次轮五十对全排对。"""
    from checks.origin.scores import separation

    site = np.repeat([0, 5, 6], 10)
    fold = np.zeros((2, 30), dtype=int)
    fold[1, 15:20] = 1
    prob = np.ones((2, 30, 11))
    prob[:, :10, 0] = 2
    prob[:, 10:15, 5] = 2
    prob /= prob.sum(axis=2, keepdims=True)
    models = {
        "package": prob,
        "linear": prob.copy(),
        "published_v4": np.full((1, 30, 11), 1 / 11),
    }
    stats = separation(models, site, fold)
    for name, n, estimate in (("right", 1, 125 / 150), ("all", 3, 17 / 18)):
        row = stats[name]
        assert row["pairs"] == n
        assert row["package"]["estimate"] == pytest.approx(estimate)
        assert row["published_v4"]["estimate"] == 0.5
        assert row["package_minus_linear"]["ci95"] == [0, 0]
        assert row["package_minus_published_v4"]["estimate"] == pytest.approx(
            estimate - 0.5
        )
    # 跨侧两对恒为一，所有重抽中三对均值都应为同右的三分之一加三分之二。
    np.testing.assert_allclose(
        stats["all"]["package"]["ci95"],
        (2 + np.array(stats["right"]["package"]["ci95"])) / 3,
    )


def test_report_counts() -> None:
    """左右分界和八成边界取等号，名单统计排除只知道左右的人。"""
    labels = Labels(np.array([0, 1, 1, 0]), np.array([0, 5, 7, -1]))
    prob = np.zeros((4, 11))
    prob[0, [0, 5]] = [0.8, 0.2]
    prob[1, [0, 5, 6]] = [0.5, 0.3, 0.2]
    prob[2, [6, 7, 8]] = [0.5, 0.1, 0.4]
    prob[3, [0, 5]] = [0.1, 0.9]
    p = np.tile(prob, (5, 1))
    side = np.column_stack((p[:, :5].sum(1), p[:, 5:].sum(1)))
    counts = report_counts({"site": p, "side": side}, labels)
    assert counts["left_correct"] == counts["right_correct"] == 1
    assert counts["confident"] == 3 and counts["confident_correct"] == 2
    assert counts["uncertain"] == 1 and counts["uncertain_correct"] == 0
    np.testing.assert_allclose(
        [counts["coverage"], counts["size"], counts["claim"]],
        [2 / 3, 5 / 3, 2.5 / 3],
    )


def test_final_replay(tmp_path: Path) -> None:
    """短窗和无单位长窗都能从参数精确复原，固定种子重训的每个张量相同。"""
    import torch

    from percuss.infer.ensemble import Ensemble
    from percuss.learn.final import fit_all, full_fold
    from percuss.learn.network import Setting
    from percuss.learn.validation import Neural

    sites = np.arange(33) % 11
    y = Labels((sites >= 5).astype(int), sites)
    test = np.arange(33) >= 3
    fold = full_fold(test)
    assert not fold.test.size and np.array_equal(fold.train, np.arange(33))
    np.testing.assert_array_equal(np.sort(fold.validation), np.flatnonzero(test))
    rng = np.random.default_rng(123)
    for length, extra in ((40, 0), (125, 1)):
        waves = Waves(
            rng.normal(size=(33, 16, length)).astype(np.float32),
            rng.normal(size=(33, extra)).astype(np.float32),
            np.arange(34),
        )
        setting = Setting(1, 2)
        method = Neural(waves, (setting,), 2)
        fitted = fit_all(method, fold, y, setting, (1.5, 0.85))
        fitted.save(tmp_path)
        reloaded = Ensemble.read(tmp_path)
        np.testing.assert_array_equal(reloaded.predict(waves), fitted.predict(waves))
        repeated = fit_all(method, fold, y, setting, (1.5, 0.85))
        assert all(
            torch.equal(v, repeated.models.state_dict()[k])
            for k, v in fitted.models.state_dict().items()
        )


def test_gate() -> None:
    """只在随包流程减线性模型的区间整体小于零时允许训练。"""
    from checks.origin.final import eligible

    for upper in (-0.001, 0.0, 0.001):
        result = {"estimate": -0.05, "ci95": [-0.1, upper]}
        assert eligible({"minus_linear": {"package": {"loss": result}}}) == (upper < 0)


def test_paper_coverage() -> None:
    """达到阈值就停，同概率按原列顺序。未知部位不计入名单，八成与报告相同。"""
    labels = Labels(np.array([0, 1, 1]), np.array([0, 1, -1]))
    p = np.tile([[0.6, 0.4], [0.5, 0.5], [1.0, 0]], (2, 1))
    assert list_counts(p, labels.site, 0.5) == pytest.approx(
        {"coverage": 0.5, "covered": 1, "size": 1, "claim": 0.55}
    )
    assert list_counts(p, labels.site, 0.6)["size"] == 1.5
    report = report_counts({"site": p, "side": p}, labels)
    for key, value in list_counts(p, labels.site, 0.8).items():
        assert report[key] == value
    counts = site_counts(labels.site)
    assert counts["side_only"] == 1 and sum(counts["sites"].values()) == 2
    assert len(counts["sites"]) == 11


def test_paper_side_rates() -> None:
    """左侧一人两次答对一次，右侧两人始终答对。按人重抽后有效的平衡准确率恒为四分之三。"""
    p = np.array([0.5, 0.1, 0.1, 0.4, 0.1, 0.1])
    rates = side_rates(np.column_stack([p, 1 - p]), np.array([0, 1, 1]))
    assert rates["left"]["estimate"] == 0.5
    assert rates["right"]["estimate"] == 1.0
    assert rates["balanced_accuracy"]["ci95"] == [0.75, 0.75]
    assert rates["balanced_accuracy"]["valid"] < 2000
