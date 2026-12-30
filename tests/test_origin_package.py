"""核对随包报告的人数和名单。"""

import numpy as np

from checks.origin_scores import report_counts
from percuss.learn.data import Labels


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
