"""从公开原件重建双拍人群，核对随包模型，再按折运行可续算的训练。"""

import csv
import hashlib
import re
import subprocess
import sys
from io import TextIOWrapper
from pathlib import Path, PurePosixPath
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from checks.origin_models import OPTIONS, SEEDS, Regression, methods
from checks.origin_scores import REPEATS, collect, shuffled, summarize
from percuss.anatomy.sites import PATCH_LEFT
from percuss.data.otva import rows
from percuss.data.pilot import pilot_ids
from percuss.infer.bundle import MODEL, calibration, verify
from percuss.infer.folds import predict
from percuss.learn.data import Dataset, Labels, Waves
from percuss.learn.validation import Neural, evaluate, folds
from percuss.metrics.classification import binary_loss, detailed, nll
from percuss.run import save, write_json
from percuss.signal.beats import paired_windows
from percuss.signal.prepare import LEADS
from percuss.sources import SOURCES, check_zip, matches
from percuss.study.records import DIAGNOSIS, WAVES, SourceError, labels


def dataset(archive: Path, diagnosis: Path) -> Dataset:
    """只解析校验通过的原件，按试验组在前、组内编号递增的顺序生成行号。"""
    for path, name in ((archive, WAVES), (diagnosis, DIAGNOSIS)):
        if not matches(path, SOURCES["otva"][name]["md5"]):
            raise SourceError(f"{name} 缺失或校验失败。")
    pilot = set(pilot_ids())
    pairs = []
    ids = []
    with ZipFile(archive) as source:
        check_zip(source)
        files = {}
        for member in source.infolist():
            path = PurePosixPath(member.filename)
            if path.suffix.lower() == ".csv" and not path.name.startswith("._"):
                (key,) = re.findall(r"(?<!\d)\d+(?!\d)", path.stem)
                files[key] = member
        if len(files) != 334 or not pilot.issubset(files):
            raise SourceError("公开记录与固定分组不符。")
        for key in sorted(files, key=lambda k: (k not in pilot, int(k))):
            with (
                source.open(files[key]) as raw,
                TextIOWrapper(raw, encoding="utf-8-sig") as stream,
            ):
                header = [s.strip().lower() for s in next(csv.reader(stream))]
                order = [header.index(name.lower()) for name in LEADS]
                signal = np.loadtxt(stream, delimiter=",", usecols=order).T
            pair = paired_windows(signal)
            if pair is not None:
                pairs.append(pair)
                ids.append(key)
    targets = labels(rows(diagnosis), np.array(ids))
    test = np.array([k not in pilot for k in ids])
    data = Dataset.build(pairs, targets["left"], targets["site"], test)
    if (len(test), test.sum(), (data.labels.site[test] >= 0).sum()) != (314, 234, 202):
        raise SourceError("双拍人数或已知部位人数与公布的不符。")
    return data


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


def cache(root: Path, data: Dataset) -> Path:
    """按实际输入及拟合代码隔离断点，避免把两次不同的实验拼起来。"""
    digest = hashlib.sha256()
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


def worker(root: Path, phase: str, repeat: int, index: int, jobs: int) -> None:
    """进程间只传工作目录和分工，每种方法每个外折完成即落盘。"""
    torch.set_num_threads(1)
    data = load(root / "data.npz")
    models = (
        {"frequency": Regression(), "shuffled": Neural(data.short, OPTIONS, SEEDS)}
        if phase == "shuffle"
        else methods(data)
    )
    for i, fold in enumerate(folds(data.test, repeat)):
        if i % jobs != index:
            continue
        for name, model in models.items():
            path = root / phase / f"{repeat}-{i}" / f"{name}.npz"
            if path.exists():
                continue
            start = perf_counter()
            result = evaluate(model, data.labels, fold, shuffle=name == "shuffled")
            save(
                path,
                rows=fold.test,
                prob=result.prob,
                threshold=np.array(result.threshold),
                settings=np.asarray(result.settings),
                seconds=np.array(perf_counter() - start),
            )


def run_split(root: Path, phase: str, repeat: int, jobs: int) -> float:
    """主进程也承担训练，连同子进程总共最多五个。"""
    start = perf_counter()
    children = [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "checks.origin",
                str(root),
                phase,
                str(repeat),
                str(i),
                str(jobs),
            ]
        )
        for i in range(1, jobs)
    ]
    try:
        worker(root, phase, repeat, 0, jobs)
    finally:
        codes = [child.wait() for child in children]
    if any(codes):
        raise RuntimeError("部分外折失败，可从上一个已完成的外折继续。")
    return perf_counter() - start


def origin(
    archive: Path, diagnosis: Path, root: Path, jobs: int, timing: dict[str, float]
) -> None:
    """先核对历史与打乱对照，再完整跑五种分法并独立重跑第一种。"""
    start = perf_counter()
    torch.set_num_threads(1)
    data = dataset(archive, diagnosis)
    reference = published(data)
    directory = cache(root, data)
    names = list(methods(data))
    timing["prepare"] = perf_counter() - start
    timing["shuffle"] = run_split(directory, "shuffle", 0, jobs)
    control = shuffled(directory, data)
    print(
        f"打乱训练标签后损失 {control['shuffled']:.4f}，频率对照 {control['frequency']:.4f}。",
        flush=True,
    )
    for repeat in range(REPEATS):
        first = not (directory / "folds").exists()
        elapsed = run_split(directory, "folds", repeat, jobs)
        timing[f"split_{repeat}"] = elapsed
        print(f"已完成第 {repeat + 1} 种分法，本次用时 {elapsed:.1f} 秒。", flush=True)
        if first:
            print(f"估计五种分法合计 {REPEATS * elapsed / 60:.1f} 分钟。", flush=True)
    timing["replay"] = run_split(directory, "replay", 0, jobs)
    for name in names:
        original = collect(directory, "folds", data, name, 1)
        replay = collect(directory, "replay", data, name, 1)
        if any(not np.array_equal(v, replay[k]) for k, v in original.items()):
            raise ValueError(f"{name} 重跑第一种分法未能逐位重现。")
    summary = summarize(directory, root / "predictions", data, names)
    write_json(
        Path("docs/research/origin-network.json"),
        {**summary, "published_v4": reference, "shuffle": control},
    )


if __name__ == "__main__":
    worker(
        Path(sys.argv[1]),
        sys.argv[2],
        int(sys.argv[3]),
        int(sys.argv[4]),
        int(sys.argv[5]),
    )
