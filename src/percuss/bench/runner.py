"""选择模型，逐折续跑，最后合并已经完成的成绩单。"""

import hashlib
import importlib
import inspect
import json
import os
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import cast

import numpy as np
import torch

from percuss.audit.worlds import audit_root
from percuss.bench import Locator, validate
from percuss.bench.exam import EXAMS, Saved, examine, select, verify
from percuss.bench.models import ROUNDS, Neighbors, trainable
from percuss.bench.scoring import score, tables
from percuss.infer.folds import Fold, folds
from percuss.run import write_json
from percuss.simulate.batch import PHYSICS_VERSION

BUILTIN = ("cnn", "ensemble", *ROUNDS, "neighbors")
EXTERNAL_ORDER = "shuffled-v1"


def external(spec: str) -> type[Locator]:
    """按命令行给出的模块和类名加载外接模型。"""
    module, sep, cls = spec.partition(":")
    if (
        not sep
        or not cls.isidentifier()
        or not all(s.isidentifier() for s in module.split("."))
    ):
        raise ValueError("请用内置模型名或 模块:类名 指定模型")
    model = getattr(importlib.import_module(module), cls, None)
    if not inspect.isclass(model):
        raise ValueError(f"{spec} 没有指向可用的类")
    return cast(type[Locator], model)


def register(runs: Path, spec: str) -> str:
    """同一个目录只能对应一种模型。修改外接实现后要换名字。"""
    identity = {"spec": spec, "physics_version": PHYSICS_VERSION}
    if spec in BUILTIN:
        name = spec
    else:
        identity["prediction_order"] = EXTERNAL_ORDER
        cls = external(spec)
        instance = cls()
        name = getattr(instance, "name", None)
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[\w][\w.-]*", name)
            or name.lower() in BUILTIN
        ):
            raise ValueError(
                "外接模型需要独立的 name，只用字母、数字、下划线、点或短横线，首字符不能是点或短横线"
            )
        if not all(
            callable(getattr(instance, key, None)) for key in ("fit", "predict")
        ):
            raise ValueError(f"{spec} 必须提供 fit 和 predict")
        identity["sha256"] = hashlib.sha256(
            Path(inspect.getfile(cls)).read_bytes()
        ).hexdigest()
    path = runs / "bench" / name / "model.json"
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError(f"{name} 目录已有不同模型或版本，请更换名字或运行目录")
    elif spec not in BUILTIN and path.parent.exists() and any(path.parent.iterdir()):
        raise ValueError(f"{name} 目录缺少模型登记，请换用空目录或新名称")
    else:
        write_json(path, identity)
    return name


def run_fold(
    data: Path, runs: Path, part: Fold, spec: str, name: str, rounds: int
) -> None:
    """固定本折的随机种子，创建模型并逐个世界考试。"""
    torch.set_num_threads(1)
    seed = 100 + part.number
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model: Locator
    if name in ("cnn", "ensemble"):
        model = Saved(name, runs, part)
    elif name == "neighbors":
        model = Neighbors()
    elif name in ROUNDS:
        model = trainable(name, rounds)
    else:
        model = external(spec)()
        if model.name != name:
            raise ValueError("同一模型各折的 name 必须相同")
    examine(data, runs, part, model, external=spec not in BUILTIN)


def fingerprint(runs: Path, parts: list[Fold], name: str) -> str:
    """续跑也核对已存的输出和 cnn 原存档，避免混用损坏的概率和旧成绩。"""
    folder = runs / "bench" / name
    digest = hashlib.sha256()
    for part in parts:
        for world in EXAMS:
            path = folder / f"fold-{part.number}" / f"{world}.npz"
            with np.load(path, allow_pickle=False) as z:
                p = validate(
                    z["probability"], 80 if world == "pilot" else 40 * len(part.exam)
                )
            if name == "cnn":
                verify(audit_root(runs), world, part.number, p)
            digest.update(p.dtype.str.encode())
            digest.update(p.tobytes())
    return digest.hexdigest()


def assess(data: Path, runs: Path, parts: list[Fold], spec: str, jobs: int) -> None:
    """补齐指定模型缺失的折，核对预测后生成或复用成绩单。"""
    name = register(runs, spec)
    folder = runs / "bench" / name
    selection = select(runs, parts, name) if name in ROUNDS else {}
    rounds = selection.get("rounds", 0)
    pending = [
        f
        for f in parts
        if any(not (folder / f"fold-{f.number}" / f"{w}.npz").exists() for w in EXAMS)
    ]
    if jobs == 1:
        for f in pending:
            run_fold(data, runs, f, spec, name, rounds)
    elif pending:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            tasks = [
                pool.submit(run_fold, data, runs, f, spec, name, rounds)
                for f in pending
            ]
            for task in tasks:
                task.result()
    signature = fingerprint(runs, parts, name)
    path = folder / "card.json"
    if path.exists() and (name != "cnn" or (folder / "paired.npz").exists()):
        if json.loads(path.read_text())["sha256"] != signature:
            raise ValueError(f"{name} 的概率与成绩单不符，停止复用")
        print(f"{name} 已核对，复用成绩单。", flush=True)
        return
    result = score(data, runs, parts, folder)
    result["sha256"] = signature
    result["selection"] = selection
    result["fit_seconds"] = (
        [
            json.loads((folder / f"fold-{p.number}/fit.json").read_text())["seconds"]
            for p in parts
        ]
        if name not in ("cnn", "ensemble")
        else []
    )
    write_json(path, result)
    print(f"{name} 成绩单已写入 {path}。", flush=True)


def current_cards(runs: Path) -> dict[str, dict]:
    """未参与本次计算的模型也要符合当前模拟器和试题顺序，才能列入汇总。"""
    cards = {}
    for path in sorted((runs / "bench").glob("*/card.json")):
        name = path.parent.name
        registry = path.with_name("model.json")
        identity = json.loads(registry.read_text()) if registry.is_file() else {}
        valid = identity.get("physics_version") == PHYSICS_VERSION
        if name in BUILTIN:
            valid = valid and identity.get("spec") == name
        else:
            valid = (
                valid
                and identity.get("prediction_order") == EXTERNAL_ORDER
                and ":" in identity.get("spec", "")
                and bool(identity.get("sha256"))
            )
        if not valid:
            print(f"{name} 缺少有效登记或版本不同，已跳过旧成绩。")
            continue
        cards[name] = json.loads(path.read_text())
    return cards


def run(
    data: Path, runs: Path, model: str | None, jobs: int, timing: dict[str, float]
) -> None:
    """先验证对照模型，任何一个世界的概率不一致就停止。"""
    for key in (
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[key] = "1"
    torch.set_num_threads(1)
    parts = folds(runs)
    specs = BUILTIN if model is None else dict.fromkeys(("cnn", model))
    for spec in specs:
        start = perf_counter()
        assess(data, runs, parts, spec, jobs)
        timing[spec] = perf_counter() - start

    cards = current_cards(runs)
    order = [k for k in BUILTIN if k in cards] + [k for k in cards if k not in BUILTIN]
    output = runs / "check/bench-tables.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    content = tables({k: cards[k] for k in order}, BUILTIN)
    if not output.exists() or output.read_text() != content:
        temp = output.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(content, encoding="utf-8")
        temp.replace(output)
