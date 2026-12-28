"""用合成权重检查六种内置模型的重放，以及同样大小的常见部位对照。"""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from percuss.anatomy.sites import DETAILED
from percuss.bench import frozen, replay
from percuss.bench.models import Network, Transformer, Trees, resnet
from percuss.bench.runner import BUILTIN
from percuss.bench.scoring import same_size, site_order
from percuss.infer.network import network
from percuss.metrics.bootstrap import Sample
from percuss.run import save, write_json
from percuss.simulate.batch import PHYSICS_VERSION
from percuss.simulate.library import BLOCK, block_path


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


def fixtures(runs: Path, query: np.ndarray) -> None:
    """在临时目录构造六类真实可加载的模型，五折复用小型合成权重。"""
    torch.manual_seed(41)
    library = replay.library(runs)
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
    cnn = replay.paths(runs, "cnn", 0)[0]
    cnn.parent.mkdir(parents=True)
    save_file(network().state_dict(), str(cnn))
    atlas = replay.paths(runs, "neighbors", 0)[0]
    save(
        atlas,
        train=np.arange(BLOCK),
        labels=np.arange(BLOCK * 2).reshape(BLOCK, 2) % 48,
    )
    for name, model in (("resnet", resnet()), ("transformer", Transformer())):
        locator = Network(name, 8)
        locator.model = model
        frozen.store_model(replay.paths(runs, name, 0)[0].parent, locator)
    tree = Trees(20)
    tree.fit(query, np.arange(len(query)) % 48, 0)
    tree_path = replay.paths(runs, "trees", 0)[0]
    frozen.store_model(tree_path.parent, tree)
    np.testing.assert_array_equal(
        frozen.tree_probabilities(tree_path, query), tree.predict(query)
    )
    for i in range(5):
        for name in BUILTIN:
            first = replay.paths(runs, name, 0)[0]
            for path in replay.paths(runs, name, i):
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.hardlink_to(first)


def test_replay(tmp_path: Path) -> None:
    """六种模型都能从保存的文件重放五折概率，五折权重相同时答案也相同。"""
    x = np.random.default_rng(4).normal(size=(60, 16, 40)).astype(np.float32)
    fixtures(tmp_path, x)
    for name in BUILTIN:
        folds = replay.predictions(tmp_path, name, x)
        assert [p.shape for p in folds] == [(60, 48)] * 5
        for p in folds:
            np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)
            np.testing.assert_array_equal(p, folds[0])
