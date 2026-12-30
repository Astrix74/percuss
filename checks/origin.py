"""从公开原件重建双拍人群，核对随包模型，再按折运行可续算的训练。"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from checks.origin_models import methods
from checks.origin_scores import REPEATS, summarize, verify_previous
from checks.origin_selection import selection
from checks.origin_transfer import additional, prepare_features
from percuss.anatomy.sites import PATCH_LEFT
from percuss.infer.bundle import MODEL, calibration, verify
from percuss.infer.folds import predict
from percuss.learn.data import Dataset, Labels, Waves
from percuss.learn.records import dataset
from percuss.learn.validation import evaluate, folds
from percuss.metrics.classification import binary_loss, detailed, nll
from percuss.run import save, write_json


def published(data: Dataset) -> dict:
    """只用原有五组权重和原校准器核对历史数字。"""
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
    site = detailed(p[known])
    correct = (left >= 0.5) == target
    result = {
        "left_correct": int(correct[target].sum()),
        "right_correct": int(correct[~target].sum()),
        "side_loss": binary_loss(left, target),
        "first": int((site.argmax(1) == y.site[known]).sum()),
        "loss": nll(site, y.site[known]),
    }
    if tuple(round(v, 3) for v in result.values()) != (35, 180, 0.246, 74, 1.782):
        raise ValueError(f"未重现随包模型的成绩。{result}")
    return result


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


def cache(root: Path, data: Dataset, features: Path) -> Path:
    """按实际输入及拟合代码隔离断点，避免把两次不同的实验拼起来。"""
    digest = hashlib.sha256()
    digest.update(features.name.encode())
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
        "checks/origin_models.py",
        "checks/origin.py",
        "checks/patient_value.py",
        "checks/patient_groups.py",
        "src/percuss/learn/data.py",
        "src/percuss/learn/network.py",
        "src/percuss/learn/validation.py",
        "src/percuss/infer/network.py",
        "uv.lock",
    ):
        digest.update(Path(path).read_bytes())
    directory = root / "cache" / digest.hexdigest()[:16]
    store(directory / "data.npz", data)
    return directory


def tasks(names: list[str], start: int, stop: int) -> list[tuple[str, int, int]]:
    """把每一种方法的每个外折作为单独任务，长任务排在前面。"""
    early = ("candidate2", "candidate1", "candidate3")
    order = [k for k in early if k in names] + [k for k in names if k not in early]
    return [
        (name, r, i) for name in order for r in range(start, stop) for i in range(5)
    ]


def worker(root: Path, features: Path, queue: Path, start: int, stop: int) -> None:
    """每个进程只准备一次模型，领取一个任务便完成一份内外折预测。"""
    torch.set_num_threads(1)
    data = load(root / "data.npz")
    models = {**methods(data), **additional(data, features)}
    splits = {r: list(folds(data.test, r)) for r in range(start, stop)}
    for name, r, i in tasks(list(models), start, stop):
        # 删除待办标记是原子操作。进程中断后，下一次只为缺少结果的任务重新建标记。
        try:
            (queue / f"{name}-{r}-{i}").unlink()
        except FileNotFoundError:
            continue
        fold = splits[r][i]
        begin = perf_counter()
        result = evaluate(models[name], data.labels, fold)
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
    root: Path, features: Path, names: list[str], start: int, stop: int, jobs: int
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
        command = [
            sys.executable,
            "-m",
            "checks.origin",
            str(root),
            str(features),
            tmp,
            str(start),
            str(stop),
        ]
        children = []
        try:
            for _ in range(1, min(jobs, pending)):
                children.append(subprocess.Popen(command))
            worker(root, features, queue, start, stop)
        finally:
            codes = [child.wait() for child in children]
        if any(codes) or any(queue.iterdir()):
            raise RuntimeError("部分方法未完成，可以继续运行。")
    return perf_counter() - begin


def origin(
    archive: Path, diagnosis: Path, root: Path, jobs: int, timing: dict[str, float]
) -> None:
    """重算各方法，核对上一轮外折预测，再按内折成绩挑选。"""
    start = perf_counter()
    torch.set_num_threads(1)
    data = dataset(archive, diagnosis)
    reference = published(data)
    timing["prepare"] = perf_counter() - start
    start = perf_counter()
    features = prepare_features(archive, root, data)
    timing["features"] = perf_counter() - start
    directory = cache(root, data, features)
    names = [*methods(data), *additional(data, features)]
    timing["first"] = run_batch(directory, features, names, 0, 1, jobs)
    if timing["first"]:
        print(
            f"第一种分法用时 {timing['first']:.1f} 秒，五种分法预计 {REPEATS * timing['first'] / 60:.1f} 分钟。",
            flush=True,
        )
    timing["remaining"] = run_batch(directory, features, names, 1, REPEATS, jobs)
    out = root / "predictions"
    verify_previous(directory, out, data, names)
    counts = selection(directory, data, REPEATS)
    summary = summarize(directory, out, data, [*names, "candidate6", "procedure"])
    target = Path("docs/research/origin-network.json")
    # 打乱实验已按相同训练与分折规则验收，保留其原始测量值。
    control = json.loads(target.read_text(encoding="utf-8"))["shuffle"]
    write_json(
        target, {**summary, **counts, "published_v4": reference, "shuffle": control}
    )


if __name__ == "__main__":
    worker(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
        int(sys.argv[4]),
        int(sys.argv[5]),
    )
