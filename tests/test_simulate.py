"""检查虚拟病人的抽样顺序和案例库的版本隔离。"""

from dataclasses import astuple
from pathlib import Path

import numpy as np
import pytest

from percuss.infer.folds import training_directory
from percuss.physics.activation import Tissue
from percuss.run import save, write_json
from percuss.simulate import batch, library
from percuss.simulate.patient import Pose, draw


def test_typical_angles_and_draw_order() -> None:
    """与 CT 朝向版同种子对照，只有第九项速度改用文献范围，后续电极抽样不变。"""
    lower = np.array([-26, -19, -9, -15, -20, 18, 0.6, 0.36, 1.5, 0.4, 12, 0])
    upper = np.array([-5, 6, 16, 15, 15, 52, 0.85, 0.48, 2.6, 0.6, 28, 0.35])
    np.testing.assert_array_equal(astuple(Pose())[:3], (lower[:3] + upper[:3]) / 2)
    assert Tissue().purkinje == 1.5
    old, new = (np.random.default_rng(20261227) for _ in range(2))
    for _ in range(20):
        previous = old.uniform(lower, upper)
        pose, tissue = draw(new)
        values = np.array(astuple(pose) + astuple(tissue))
        np.testing.assert_array_equal(np.delete(values, 8), np.delete(previous, 8))
        np.testing.assert_allclose(values[8], 1 + (previous[8] - 1.5) / 1.1, rtol=1e-14)
        np.testing.assert_array_equal(old.normal(size=(9, 3)), new.normal(size=(9, 3)))


def test_versioned_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """切换输入时复用完整波形，改变物理版本时拒绝旧检查和案例库。"""
    calls = []

    def generate(data, runs, folder, cases, seed, jobs, on_complete) -> None:
        """生成一个可辨认的合成小块，用调用次数检查缓存。"""
        calls.append(batch.PHYSICS_VERSION)
        for case in cases:
            save(folder / f"{case.index}.npz", sinus=np.full((8, 40), len(calls)))
        on_complete()

    def build(use_sinus: bool) -> Path:
        """保存本次检查结论，并通过实际生成入口选择目录。"""
        write_json(
            tmp_path / "check/physics.json",
            {
                "physics_version": batch.PHYSICS_VERSION,
                "eligible": True,
                "use_sinus": use_sinus,
            },
        )
        library.build(tmp_path, tmp_path, 1, 1)
        root, manifest = library.current_library(tmp_path)
        assert manifest["use_sinus"] == use_sinus
        return root

    monkeypatch.setattr(library, "generate", generate)
    first = build(True)
    morphology = batch.physics_root(tmp_path) / "morphology"
    paired = training_directory(first, 1, True)
    save(paired / "fold-0/exam.npz", version=np.array(1))
    assert first == build(False) and len(calls) == 1
    pvc = training_directory(first, 1, False)
    assert pvc != paired and not (pvc / "fold-0/exam.npz").exists()
    monkeypatch.setattr(batch, "PHYSICS_VERSION", "test-new")
    assert batch.physics_root(tmp_path) / "morphology" != morphology
    with pytest.raises(ValueError, match="版本"):
        library.plan(tmp_path)
    with pytest.raises(ValueError, match="版本"):
        library.load_library(first)
    second = build(False)
    assert first != second and len(calls) == 2
    assert training_directory(second, 1, False) != pvc
    assert (paired / "fold-0/exam.npz").exists()
