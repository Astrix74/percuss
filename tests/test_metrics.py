"""检查按病人重抽的配对区间、并列处理和带权中位数。"""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from percuss.metrics.bootstrap import Sample, medians, weights


def test_paired_auc_with_ties() -> None:
    """在含重复病人与并列分数的重抽样本上用逐次排序复核加权 AUC 差。"""
    from percuss.metrics.bootstrap import paired_auc_interval, paired_samples

    y = np.arange(16) % 3 == 0
    model = np.arange(16) % 4
    other = np.arange(16) % 5
    samples = paired_samples(y, 60)
    delta = [
        np.asarray(roc_auc_score(y[i], model[i])).item()
        - np.asarray(roc_auc_score(y[i], other[i])).item()
        for i in samples
    ]
    np.testing.assert_allclose(
        paired_auc_interval(y, model, other, samples),
        np.quantile(delta, [0.025, 0.975]),
    )


def test_sample_and_auc() -> None:
    """重抽病人时保留每个病人的全部心跳，和展开后的逐次计算对照，并列各半。"""
    a = weights(6, 20)
    assert (a.sum(1) == 6).all()
    person = np.repeat(np.arange(6), 4)
    sample = Sample(a, person)
    y = np.tile([True, False, False, True], 6)
    v = np.arange(24) % 5
    score = sample.auc(y, v)
    avg = sample.mean(v)
    for i, wt in enumerate(a):
        ix = np.repeat(np.arange(len(v)), wt[person].astype(int))
        assert score[i] == pytest.approx(roc_auc_score(y[ix], v[ix]))
        assert avg[i] == pytest.approx(v[ix].mean())
    np.testing.assert_array_equal(sample.auc(y, np.ones(len(y))), 0.5)


def test_medians() -> None:
    """向量中位数必须与逐次展开重抽相同，覆盖重复值、偶数、零权重和极端重抽。"""
    x = np.random.default_rng(3).integers(-8, 9, (20, 2, 18))
    counts = weights(20, 12)
    counts[-1] = 0
    counts[-1, -1] = 20
    expected = np.stack(
        [np.median(np.repeat(x, w.astype(int), axis=0), axis=0) for w in counts]
    )
    np.testing.assert_array_equal(medians(x, counts), expected)
    np.testing.assert_array_equal(medians(x, counts / 20), expected)
