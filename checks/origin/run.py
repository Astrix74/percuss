"""从公开原件重建双拍人群，核对随包模型，再按折运行可续算的训练。

运行 uv run python -m checks origin 更新 docs/research/origin-network.json，单独运行 origin-shuffle 写入 runs/origin/shuffle.json。
"""

import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from checks.origin.models import (
    OPTIONS,
    SEEDS,
    SHUFFLES,
    VARIANTS,
    Regression,
    methods,
    variants,
)
from checks.origin.scores import REPEATS, shuffled, summarize, verify_previous
from checks.origin.selection import selection
from checks.origin.transfer import additional, prepare_features
from percuss.anatomy.sites import PATCH_LEFT
from percuss.data.otva import rows
from percuss.infer.bundle import MODEL, calibration, verify
from percuss.infer.folds import predict
from percuss.infer.waves import Waves
from percuss.learn.data import Dataset, Labels
from percuss.learn.records import alternatives, records
from percuss.learn.validation import Method, Neural, evaluate, folds
from percuss.metrics.classification import binary_loss, detailed, nll
from percuss.run import save, write_json


def published(data: Dataset) -> tuple[dict, dict[str, np.ndarray]]:
    """核对公布的 v4。左右概率从全部 48 块按侧相加，只有部位名单和部位损失等细分指标在 11 类内归一。"""
    verify()
    x = data.short.x[data.test]
    y = data.labels.take(data.test)
    raw = np.mean(
        [predict(MODEL / f"model-{i}.safetensors", x) for i in range(5)],
        axis=0,
        dtype=float,
    )
    p = calibration().apply(raw)
    left = p[:, PATCH_LEFT].sum(1)
    target = y.side == 0
    known = y.site >= 0
    site = detailed(p)
    correct = (left >= 0.5) == target
    result = {
        "left_correct": int(correct[target].sum()),
        "right_correct": int(correct[~target].sum()),
        "side_loss": binary_loss(left, target),
        "first": int((site[known].argmax(1) == y.site[known]).sum()),
        "loss": nll(site[known], y.site[known]),
    }
    if tuple(round(v, 3) for v in result.values()) != (35, 180, 0.246, 74, 1.782):
        raise ValueError(f"未重现随包模型的成绩。{result}")
    return result, {"side": np.column_stack((left, 1 - left)), "site": site}


def store(path: Path, data: Dataset) -> None:
    """为各折进程共享数值数组，不缓存公开编号。"""
    save(
        path,
        short=data.short.x,
        long=data.long.x,
        amplitude=data.long.amplitude,
        offsets=data.long.offsets,
        side=data.labels.side,
        site=data.labels.site,
        test=data.test,
        fallback=np.array(data.fallback),
    )


def load(path: Path) -> Dataset:
    """从本次运行的本地文件读回输入，禁用对象反序列化。"""
    with np.load(path, allow_pickle=False) as z:
        return Dataset(
            Waves.single(z["short"]),
            Waves(z["long"], z["amplitude"], z["offsets"]),
            Labels(z["side"], z["site"]),
            z["test"],
            int(z["fallback"]),
        )


def cache(root: Path, data: Dataset, features: Path | None) -> Path:
    """按实际输入及拟合代码隔离断点，避免把两次不同的实验拼起来。"""
    digest = hashlib.sha256()
    digest.update(features.name.encode() if features else b"shuffle")
    for a in (
        data.short.x,
        data.long.x,
        data.long.amplitude,
        data.long.offsets,
        data.labels.site,
        data.labels.side,
        data.test,
    ):
        digest.update(a.tobytes())
    for path in (
        "checks/origin/models.py",
        "src/percuss/learn/records.py",
        "src/percuss/signal/beats.py",
        "src/percuss/learn/linear.py",
        "src/percuss/learn/features.py",
        "src/percuss/learn/data.py",
        "src/percuss/learn/network.py",
        "src/percuss/learn/validation.py",
        "src/percuss/infer/network.py",
        "src/percuss/infer/structure.py",
        "src/percuss/infer/ensemble.py",
        "src/percuss/infer/waves.py",
        "uv.lock",
    ):
        digest.update(Path(path).read_bytes())
    directory = root / "cache" / digest.hexdigest()[:16]
    store(directory / "data.npz", data)
    return directory


def tasks(names: list[str], start: int, stop: int) -> list[tuple[str, int, int]]:
    """把每一种方法的每个外折作为单独任务，长任务排在前面。"""
    early = (
        "candidate2",
        "relative",
        "no_amplitude",
        "median",
        "compact",
        "candidate1",
        "candidate3",
    )
    order = [k for k in early if k in names] + [k for k in names if k not in early]
    return [
        (name, r, i) for name in order for r in range(start, stop) for i in range(5)
    ]


def prepare_inputs(root: Path, median: Waves, compact: Waves) -> None:
    """把两个需要重取原始波形的变体保存给并行进程。"""
    for name, waves in (("median", median), ("compact", compact)):
        save(
            root / f"{name}.npz",
            x=waves.x,
            amplitude=waves.amplitude,
            offsets=waves.offsets,
        )


def load_inputs(path: Path) -> Waves:
    """读回一个输入变体，不含标签。"""
    with np.load(path, allow_pickle=False) as z:
        return Waves(z["x"], z["amplitude"], z["offsets"])


def worker(
    root: Path, features: Path | None, queue: Path, start: int, stop: int
) -> None:
    """每个进程只准备一次模型，领取一个任务便完成一份内外折预测。"""
    torch.set_num_threads(1)
    data = load(root / "data.npz")
    models: dict[str, Method]
    if features is None:
        models = {"frequency": Regression()}
        models.update({name: Neural(data.short, OPTIONS, SEEDS) for name in SHUFFLES})
    else:
        models = {**methods(data), **additional(data, features)}
        if (root / "median.npz").exists():
            models.update(
                variants(
                    data,
                    load_inputs(root / "median.npz"),
                    load_inputs(root / "compact.npz"),
                )
            )
    splits = {r: list(folds(data.test, r)) for r in range(start, stop)}
    for name, r, i in tasks(list(models), start, stop):
        # 删除待办标记是原子操作。进程中断后，下一次只为缺少结果的任务重新建标记。
        try:
            (queue / f"{name}-{r}-{i}").unlink()
        except FileNotFoundError:
            continue
        fold = splits[r][i]
        begin = perf_counter()
        # 只换标签排列，训练种子、内外折及设置在三次之间不变。
        seed = fold.seed + 100000 * SHUFFLES.index(name) if name in SHUFFLES else None
        result = evaluate(models[name], data.labels, fold, shuffle_seed=seed)
        save(
            root / "folds" / f"{r}-{i}" / f"{name}.npz",
            rows=fold.test,
            prob=result.prob,
            threshold=np.array(result.threshold),
            validation_rows=fold.train[fold.validation],
            validation=result.validation,
            settings=np.asarray(result.settings),
            seconds=np.array(perf_counter() - begin),
        )


def run_batch(
    root: Path,
    features: Path | None,
    names: list[str],
    start: int,
    stop: int,
    jobs: int,
) -> float:
    """用临时待办目录按方法和外折动态分派，主进程也计算，总共至多七个进程。"""
    if not 1 <= jobs <= 7:
        raise ValueError("训练进程数必须在一到七之间。")
    begin = perf_counter()
    with TemporaryDirectory(dir=root) as tmp:
        queue = Path(tmp)
        pending = 0
        for name, r, i in tasks(names, start, stop):
            if not (root / "folds" / f"{r}-{i}" / f"{name}.npz").exists():
                (queue / f"{name}-{r}-{i}").touch()
                pending += 1
        if not pending:
            return 0.0
        spawn = get_context("spawn")
        children = []
        try:
            for _ in range(1, min(jobs, pending)):
                child = spawn.Process(
                    target=worker, args=(root, features, queue, start, stop)
                )
                child.start()
                children.append(child)
            worker(root, features, queue, start, stop)
        finally:
            for child in children:
                child.join()
        if any(child.exitcode for child in children) or any(queue.iterdir()):
            raise RuntimeError("部分方法未完成，可以继续运行。")
    return perf_counter() - begin


def shuffle_check(root: Path, data: Dataset, jobs: int) -> dict:
    """独立计算第一种分法的频率对照与三次打乱，不依赖预训练权重或旧汇总。"""
    directory = cache(root, data, None)
    run_batch(directory, None, ["frequency", *SHUFFLES], 0, 1, jobs)
    control = shuffled(directory, data)
    write_json(root / "shuffle.json", control)
    print(json.dumps(control, ensure_ascii=False), flush=True)
    return control


def origin(
    archive: Path, diagnosis: Path, root: Path, jobs: int, timing: dict[str, float]
) -> None:
    """重算各方法，核对上一轮外折预测，再按内折成绩挑选。"""
    start = perf_counter()
    torch.set_num_threads(1)
    data, pairs = records(archive, diagnosis)
    reference, published_v4 = published(data)
    timing["prepare"] = perf_counter() - start
    start = perf_counter()
    features = prepare_features(archive, root, data)
    timing["features"] = perf_counter() - start
    directory = cache(root, data, features)
    if not all((directory / f"{k}.npz").exists() for k in ("median", "compact")):
        prepare_inputs(directory, *alternatives(archive, pairs))
    names = [*methods(data), *additional(data, features)]
    tasks_to_run = [*names, *VARIANTS]
    timing["first"] = run_batch(directory, features, tasks_to_run, 0, 1, jobs)
    if timing["first"]:
        print(
            f"第一种分法用时 {timing['first']:.1f} 秒，五种分法预计 {REPEATS * timing['first'] / 60:.1f} 分钟。",
            flush=True,
        )
    timing["remaining"] = run_batch(directory, features, tasks_to_run, 1, REPEATS, jobs)
    out = root / "predictions"
    counts = selection(directory, data, REPEATS)
    counts["package"] = selection(directory, data, REPEATS, package=True)
    names.extend(
        [
            "candidate6",
            "procedure",
            *VARIANTS,
            "package_mean",
            "package",
            "linear_calibrated",
            "control_mean",
        ]
    )
    previous = [k for k in names if (out / f"{k}.npz").exists()]
    verify_previous(directory, out, data, previous)
    summary = summarize(directory, out, data, names, published_v4)
    summary["site_counts"]["recordings"] = sum(
        bool(row["HospitalID"]) for row in rows(diagnosis)
    )
    target = Path("docs/research/origin-network.json")
    control = shuffle_check(root, data, jobs)
    write_json(
        target, {**summary, **counts, "published_v4": reference, "shuffle": control}
    )
