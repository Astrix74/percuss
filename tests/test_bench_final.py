"""只在临时目录用合成输入验证主评分之后的六模型比较。"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from typer.testing import CliRunner

from percuss.anatomy.sites import DETAILED
from percuss.bench import final, frozen
from percuss.bench.models import Network, Transformer, Trees, resnet
from percuss.bench.scoring import same_size, site_order
from percuss.cli import app
from percuss.infer.network import network
from percuss.metrics.bootstrap import Sample
from percuss.metrics.classification import side
from percuss.run import save, write_json
from percuss.simulate.batch import PHYSICS_VERSION
from percuss.simulate.library import BLOCK, block_path
from percuss.study.files import read_only, seal, stamp


def test_same_size() -> None:
    """两次抽样的个数和人数构成都变，固定的只有排序。"""
    site = np.array([0, 0, 1, 2])
    order = site_order(np.array([2, 1, 0, 0, -1]))
    np.testing.assert_array_equal(order, DETAILED)
    sample = Sample(np.array([[1, 1, 1, 1], [2, 0, 0, 2]]), np.arange(4))
    result = same_size(
        sample,
        site,
        order,
        [{"site_size": np.array([1.5, 2.25])}, {"site_size": np.array([11, 3])}],
    )
    # 原样本 1.5 个覆盖 2.5/4。重抽 2.25 个覆盖 2/4 + 0.25 * 2/4。
    np.testing.assert_allclose(result, [[0.625, 0.625], [1, 1]])


def temporary_exam(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """只让被测入口看到临时的假终考目录和假仓库。"""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "study").mkdir()
    locked = tmp_path / "locked"
    monkeypatch.setattr(final, "locked_directory", lambda: locked)
    return locked


def complete(locked: Path, corrupt: str = "") -> np.ndarray:
    """模拟主评分的两份只读文件和完成凭据，故意留两人缺一类心跳。"""
    history = locked / "study"
    history.mkdir(parents=True)
    i = np.arange(250)
    site = DETAILED[i % 11]
    left = side(site)
    site[3] = -1
    x = np.random.default_rng(4).normal(size=(250, 16, 40)).astype(np.float32)
    content = {"ids": i.astype(str), "x": x, "has_pvc": i != 0, "has_sinus": i != 1}
    checks = {
        "beats.npz": seal(history / "beats.npz", content, arrays=True),
        "labels.npz": seal(
            history / "labels.npz", {"site": site, "left": left}, arrays=True
        ),
    }
    if corrupt:
        checks[corrupt] = "0" * 64
    stamp(history / "completed.json", sha256=checks)
    return x[2:]


def test_refuse_before_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """主评分完成前，补充考试不得读取模型或逐人数据。"""
    locked = temporary_exam(tmp_path, monkeypatch)

    def forbidden(*args: object) -> None:
        """发现提前读取时立即使测试失败。"""
        pytest.fail("主评分前不能读取任何其他文件")

    monkeypatch.setattr(final, "read_inputs", forbidden)
    monkeypatch.setattr(final, "manifest", forbidden)
    monkeypatch.setattr(final, "read_only", forbidden)
    with pytest.raises(ValueError, match="主评分尚未完成"):
        final.run_exam(tmp_path)
    assert not locked.exists()


@pytest.mark.parametrize("corrupt", ["beats.npz", "labels.npz"])
def test_bad_data_consumes_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt: str
) -> None:
    """评分开始后即使数据校验失败，也不能再次考试。"""
    locked = temporary_exam(tmp_path, monkeypatch)
    complete(locked, corrupt)
    stub = {"pilot_site_order": DETAILED.tolist()}
    write_json(final.MANIFEST, stub)
    monkeypatch.setattr(final, "manifest", lambda *_: stub)
    with pytest.raises(ValueError, match="校验失败"):
        final.run_exam(tmp_path)
    read_only(locked / "bench/started.json")
    assert not final.RESULT.exists()
    with pytest.raises(ValueError, match="不能重开"):
        final.run_exam(tmp_path)


def fixtures(runs: Path, query: np.ndarray) -> None:
    """在临时目录构造六类真实可加载的模型，五折复用小型合成权重。"""
    torch.manual_seed(41)
    library = final.library(runs)
    write_json(
        library / "manifest.json",
        {"physics_version": PHYSICS_VERSION, "patients": 4500},
    )
    block = block_path(library, 0, BLOCK)
    rng = np.random.default_rng(5)
    save(
        block,
        ectopic=rng.normal(size=(BLOCK, 2, 8, 40)).astype(np.float32),
        sinus=rng.normal(size=(BLOCK, 8, 40)).astype(np.float32),
        position=np.zeros((BLOCK, 2, 3)),
        site=np.zeros((BLOCK, 2)),
        heart=np.zeros(BLOCK),
        torso=np.zeros(BLOCK),
    )
    for start in range(BLOCK, 4500, BLOCK):
        block_path(library, start, BLOCK).hardlink_to(block)
    cnn = final.paths(runs, "cnn", 0)[0]
    cnn.parent.mkdir(parents=True)
    save_file(network().state_dict(), str(cnn))
    atlas = final.paths(runs, "neighbors", 0)[0]
    save(
        atlas,
        train=np.arange(BLOCK),
        labels=np.arange(BLOCK * 2).reshape(BLOCK, 2) % 48,
    )
    for name, model in (("resnet", resnet()), ("transformer", Transformer())):
        locator = Network(name, 8)
        locator.model = model
        frozen.store_model(final.paths(runs, name, 0)[0].parent, locator)
    tree = Trees(20)
    tree.fit(query, np.arange(len(query)) % 48, 0)
    tree_path = final.paths(runs, "trees", 0)[0]
    frozen.store_model(tree_path.parent, tree)
    np.testing.assert_array_equal(
        frozen.tree_probabilities(tree_path, query), tree.predict(query)
    )
    for i in range(5):
        for name in final.BUILTIN:
            first = final.paths(runs, name, 0)[0]
            for path in final.paths(runs, name, i):
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.hardlink_to(first)
    write_json(final.MANIFEST, final.manifest(runs, DETAILED))


def test_exam_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """先校验全部模型，标记完成后才接触逐人输入，评分文件不得含病人编号。"""
    locked = temporary_exam(tmp_path, monkeypatch)
    x = complete(locked)
    runs = tmp_path / "runs"
    fixtures(runs, x)
    cli = CliRunner()
    args = ["bench", "--exam", "--runs", str(runs)]
    original = final.read_inputs
    visits = []

    def check_marker(history: Path, checks: dict):
        """在读取逐人资料的瞬间核对开始标记。"""
        read_only(locked / "bench/started.json")
        visits.append(history)
        return original(history, checks)

    monkeypatch.setattr(final, "read_inputs", check_marker)
    archive = final.paths(runs, "trees", 4)[0]
    data = archive.read_bytes()
    archive.write_bytes(data + b"changed")
    changed = cli.invoke(app, args)
    assert changed.exit_code == 1 and "模型文件校验失败" in changed.output
    assert not visits and not (locked / "bench").exists()
    archive.write_bytes(data)

    success = cli.invoke(app, args)
    assert success.exit_code == 0, (success.output, success.exception)
    read_only(final.RESULT)
    summary = json.loads(final.RESULT.read_text())
    assert summary["patients"] == 248 and summary["detailed_patients"] == 247
    assert "ids" not in final.RESULT.read_text()
    assert set(summary["models"]) == set(final.BUILTIN)
    for name in final.BUILTIN:
        path = locked / "bench" / (name + ".npz")
        read_only(path)
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["included"], np.arange(250) >= 2)
            assert z["probability"].shape == (248, 5, 48)
        row = summary["models"][name]
        gain = row["metrics"]["cover_minus_same_size"]
        assert gain["valid"] == 2000
        assert row["recognizes_sites"] == (gain["ci95"][0] > 0)
    assert summary["universal_failure"] == all(
        m["metrics"]["site_cover"]["ci95"][1] < 0.80 for m in summary["models"].values()
    )
    again = cli.invoke(app, args)
    assert again.exit_code == 1 and "不能重开" in again.output
    assert visits == [locked / "study"]
