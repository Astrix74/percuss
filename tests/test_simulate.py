"""检查虚拟病人的抽样顺序和案例库的版本隔离。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from test_physics import miniature

from checks.simulation.physics import sphere
from percuss.infer.folds import training_directory
from percuss.physics.activation import Tissue
from percuss.run import save, write_json
from percuss.simulate import batch, library
from percuss.simulate.patient import Patient, Pose, draw, position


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


def test_place_before_rotation() -> None:
    """用偏离中心的瓣膜区分绕心室中心旋转和旋转后重新对准瓣膜。"""
    heart = miniature()
    nodes = heart.nodes + [3, 4, 5]
    heart = replace(heart, nodes=nodes, marks=np.array([[3.0, -1, 5]]))
    torso = replace(sphere(120, 1), electrodes=np.zeros((9, 3)))
    align = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    rotation, shift, _ = position(
        heart, torso, align, Pose(x=0, y=90, z=0, left=2, up=4)
    )
    # 对齐后瓣膜在中心左方 5 mm。先把瓣膜放到 (15, 3)，再绕 y 轴转 90 度。
    # 搜索皮肤间隙只改变 y，故仅检查 x、z。
    placed = nodes @ rotation.T + shift
    valve = heart.marks[0] @ rotation.T + shift
    np.testing.assert_allclose(placed.mean(0)[[0, 2]], [10, 3])
    np.testing.assert_allclose(valve[[0, 2]], [10, -2])


def test_beats_per_patient(monkeypatch: pytest.MonkeyPatch) -> None:
    """在有全部十五类部位的合成心肌上抽起点并生成两类波形。"""
    heart = miniature()
    site = np.arange(len(heart.nodes)) % 15
    heart = replace(heart, site=site)
    rng = np.random.default_rng(25)
    weights = rng.normal(size=(9, len(site)))
    patient = Patient(heart, weights, Tissue(), {})
    ecg = Mock(wraps=batch.ecg)
    monkeypatch.setattr(batch, "ecg", ecg)
    result = batch.simulate(patient, rng, batch.origins(heart, rng))
    counts = np.bincount(result["site"], minlength=15)
    np.testing.assert_array_equal(counts[:13], np.full(13, 2))
    assert counts[13:].sum() == 14
    np.testing.assert_array_equal(result["site"], site[result["source"]])
    assert result["ectopic"].shape == (40, 8, 40)
    assert result["sinus"].shape == (8, 40)
    assert ecg.call_count == 41


def test_resume_only_missing_people(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """完整块不再需要单人文件，未合并的块只重算缺失编号。"""
    monkeypatch.setattr(library, "BLOCK", 3)
    root = library.library_directory(tmp_path, library.plan(tmp_path), True)
    first = library.block_path(root, 0, 3)
    save(first, sample=np.arange(3))
    for i in (3, 5):
        save(root / f"people/{i}.npz", sample=np.array(i))

    # 让建库、分组、断点检查和按编号合并都走实际代码，只替换网格和单人计算。
    monkeypatch.setattr(batch, "ProcessPoolExecutor", ThreadPoolExecutor)
    for name in (
        "prepare_models",
        "load_torso",
        "cached_boundary",
        "Grid",
        "load_heart",
        "alignment",
        "patient",
        "origins",
    ):
        monkeypatch.setattr(batch, name, lambda *args: None)
    # 每个编号的首个随机数固定，用它识别实际重算了谁。
    indices = {
        np.random.default_rng([library.SEED, i]).integers(2**31): i for i in range(7)
    }
    calls = []

    def simulate(person, rng, sources) -> dict:
        """把病例编号写入合成结果，供合并后核对顺序。"""
        index = indices[rng.integers(2**31)]
        calls.append(index)
        return {"sample": np.array(index)}

    monkeypatch.setattr(batch, "simulate", simulate)
    library.build(tmp_path, tmp_path, 7, 1, single=True)
    assert calls == [4, 6]
    for start, count in ((0, 3), (3, 3), (6, 1)):
        with np.load(library.block_path(root, start, count)) as block:
            np.testing.assert_array_equal(
                block["sample"], np.arange(start, start + count)
            )
    library.build(tmp_path, tmp_path, 7, 1, single=True)
    assert calls == [4, 6]
