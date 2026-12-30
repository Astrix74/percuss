"""用手造数据检查外部方法移植、分组、参考对照和评分。"""

import json
from pathlib import Path

import numpy as np
import pytest


def test_external_features() -> None:
    """确认导联顺序、窗口左右边界、八路输入及特征顺序。"""
    from checks.bench.site_models import twelve, upf, vae_input, zheng

    waves = np.zeros((3, 8, 40))
    waves[:, 0] = np.arange(40)
    waves[(0, 1, 2), 1, (0, 18, 39)] = 50
    x = twelve(waves)
    assert x.shape == (3, 12, 40)
    assert x[1, 2, 18] == 32 and x[1, 3, 18] == -34
    np.testing.assert_array_equal(zheng(waves)[:, 0], [0, 2, 8])
    a = vae_input(waves).reshape(3, 12, 100)
    np.testing.assert_array_equal(a[:, :, [0, -1]], x[:, :, [0, -1]])
    waves = np.random.default_rng(10).normal(size=(2, 8, 40))
    waves[0, 2:4] = -np.abs(waves[0, 2:4]) - 2
    waves[0, 4] = np.abs(waves[0, 4]) + 2
    out = upf(waves)
    assert out.shape == (2, 73) and out[0, -1] == 3
    np.testing.assert_allclose(np.maximum(out[:, 0:72:6], -out[:, 1:72:6]), 1)
    with pytest.raises(ValueError):
        twelve(np.zeros((4, 16, 40)))


def test_checked_source(tmp_path: Path) -> None:
    """来源文件不同即拒绝，不能先导入再检查。"""
    from checks.bench.site_models import author_vae

    source = tmp_path / "models.py"
    source.write_text("raise AssertionError")
    with pytest.raises(ValueError, match="校验"):
        author_vae(source)


def test_external_groups() -> None:
    """训练组合排除平均躯干和第零折的留出心脏、躯干。"""
    from checks.bench.external_sites import training_cases

    train = training_cases()
    assert len(train) == 320
    assert np.all(train // 20 > 0)
    assert not np.any((train % 20 + 1) % 5 == 0)
    assert not np.any((train // 20) % 5 == 0)


def test_external_scores(tmp_path: Path) -> None:
    """同侧首选和全局首选不同。完全漏掉正确侧时不能平手捡分。"""
    from checks.bench.external_sites import diagnostics, write_answer
    from percuss.bench.datasets import export
    from percuss.bench.exchange import evaluate, read_inputs

    y = np.array([0, 1, 6])
    p = np.zeros((3, 11))
    p[0, 5], p[0, 0] = 0.8, 0.2
    p[1, 1], p[2, 0] = 1, 1
    d = diagnostics(y, p)
    assert d["known_side_correct"] == 2 and d["zero_true"] == 1
    assert d["missing_side"] == 1
    assert d["macro_recall"] == pytest.approx(1 / 3)
    assert d["zero_hits"] == 2
    q = tmp_path / "q"
    export(q, "site11")
    _, digest, ids, _ = read_inputs(q / "inputs.jsonl")
    dest = tmp_path / "answers"
    write_answer(dest, digest, ids, "test", "real", np.ones((len(ids), 11)) / 11)
    data = evaluate(q / "private/key.json", dest)
    assert data["submission"]["clinical_use"] == ["fit"]
    assert data["metrics"]["total"] == 19
    assert not any(i in json.dumps(data) for i in ids)


def test_no_empty_training_class() -> None:
    """11 类不能缺类后按列号错放概率。"""
    from checks.bench.site_models import train

    with pytest.raises(ValueError, match="11 类"):
        train("zheng", np.ones((2, 8, 40)), np.array([0, 2]), Path("unused"))


def test_external_record() -> None:
    """正式汇总的方案、行数、类计数和比较对象彼此一致。"""
    import hashlib

    from checks.bench.external_sites import LABELS, METHODS, PLAN, RESEARCH, UPSTREAM

    ref = json.loads((RESEARCH / "external-sites.json").read_text())
    assert (
        ref["plan"]
        == PLAN
        == hashlib.sha256(
            (RESEARCH / "external-sites-plan.md").read_bytes()
        ).hexdigest()
    )
    assert ref["vae_sha256"] == UPSTREAM
    assert sum(ref["training_counts"]["real"].values()) == 68
    assert sum(ref["training_counts"]["simulation"].values()) == 7040
    sim = {"simulation-single-cnn", *(f"simulation-{m}" for m in METHODS)}
    clinical = sim | {
        "cnn",
        "cnn-calibrated",
        "real-frequency",
        "real-v2-frequency",
        *(f"real-{m}" for m in METHODS),
    }
    for ds, n, methods in (("simulation", 2200, sim), ("otva", 202, clinical)):
        rows = ref["scores"][ds]
        assert set(rows) == methods
        for name, row in rows.items():
            metrics, extra = row["metrics"], row["diagnostics"]
            assert metrics["answered"] == metrics["total"] == n
            assert sum(extra["first_choices"].values()) == n
            assert list(metrics["per_class"]) == list(LABELS)
            scores = list(metrics["per_class"].values())
            assert sum(v["correct"] for v in scores) == metrics["correct"]
            assert sum(not v["correct"] for v in scores) == extra["zero_hits"]
            assert np.mean([v["recall"] for v in scores]) == pytest.approx(
                extra["macro_recall"]
            )
            if name.split("-", 1)[-1] in METHODS:
                other = (
                    "simulation-single-cnn"
                    if name.startswith("simulation-")
                    else "real-frequency"
                )
                assert row["against"] == other
                diff = metrics["accuracy"] - rows[other]["metrics"]["accuracy"]
                assert row["difference"]["estimate"] == pytest.approx(diff)
                assert row["difference"]["valid"] == 2000
