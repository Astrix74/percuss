"""保存可重放的模型。树只存数值，不反序列化 Python 对象。"""

import itertools
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
from sklearn.utils.extmath import softmax

from percuss.bench.models import Network, Transformer, Trees, resnet
from percuss.infer.network import probabilities
from percuss.run import save


def artifact(folder: Path, name: str) -> Path:
    """权重与该折各世界的概率放在同一目录。"""
    return folder / ("model.npz" if name == "trees" else "model.safetensors")


def store_model(folder: Path, model: Network | Trees) -> None:
    """按训练顺序展开每轮的树。offsets 记录每棵树从哪个节点开始。"""
    folder.mkdir(parents=True, exist_ok=True)
    path = artifact(folder, model.name)
    if isinstance(model, Network):
        temp = path.with_suffix(".part")
        save_file(model.model.state_dict(), str(temp))
        temp.replace(path)
        return

    classifier = model.classifier
    np.testing.assert_array_equal(classifier.classes_, np.arange(48))
    if model.pca.components_ is None:
        raise ValueError("提升树缺少已拟合的主成分")
    nodes = [tree.nodes for stage in classifier._predictors for tree in stage]
    save(
        path,
        mean=model.pca.mean_,
        components=model.pca.components_,
        baseline=classifier._baseline_prediction,
        offsets=np.cumsum([0, *map(len, nodes)]),
        nodes=np.concatenate(nodes),
    )


def tree_probabilities(path: Path, x: np.ndarray) -> np.ndarray:
    """按本项目固定的 scikit-learn 版本重放纯数值特征的多分类提升树。"""
    with np.load(path, allow_pickle=False) as z:
        axes = z["components"].T
        features = x.reshape(len(x), -1) @ axes
        features -= z["mean"][None] @ axes
        baseline = z["baseline"]
        nodes, offsets = z["nodes"], z["offsets"]

    # 与训练时相同，先用 float32 投影，再把连续特征交给各棵树。
    features = np.asarray(features, dtype=np.float64)
    scores = np.broadcast_to(baseline, (len(x), 48)).copy(order="F")
    empty = np.empty((0, 8), dtype=np.uint32)
    mapping = np.zeros(features.shape[1], dtype=np.uint32)
    for i, (lo, hi) in enumerate(itertools.pairwise(offsets)):
        tree = TreePredictor(nodes[lo:hi], empty, empty)
        scores[:, i % 48] += tree.predict(features, empty, mapping, 1)
    return softmax(scores)


def trained_probabilities(name: str, path: Path, x: np.ndarray) -> np.ndarray:
    """用已保存的网络或提升树计算终考的原始分块概率。"""
    if name == "trees":
        return tree_probabilities(path, x)
    network = resnet() if name == "resnet" else Transformer()
    network.load_state_dict(load_file(str(path)))
    return probabilities(network.eval(), x)
