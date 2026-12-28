"""冻结研究输入，分两步打开。开考凭据随原始文件保存，换工作副本也不会重置。"""

import hashlib
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path

import numpy as np

from percuss.audit.mismatch import TRAINING, weight_path
from percuss.audit.worlds import audit_root, folds, predict
from percuss.data.fetch import SOURCES, matches
from percuss.infer.calibrate import Calibration, fit
from percuss.physics.simulation import PHYSICS_VERSION
from percuss.study.records import DIAGNOSIS, WAVES, cohort, diagnoses, extract
from percuss.study.scoring import Arrays, score


def sha(path: Path) -> str:
    """大文件分块计算 SHA-256，不把整个压缩包读入内存。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seal(path: Path, content: dict, *, arrays: bool = False) -> str:
    """独占创建并同步文件，未写完时也不允许第二个进程覆盖。"""
    with path.open("xb") as stream:
        if arrays:
            np.savez(stream, allow_pickle=False, **content)
        else:
            stream.write(
                (
                    json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n"
                ).encode()
            )
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o400)
    return sha(path)


def read_only(path: Path, expected: str | None = None) -> None:
    """拒绝链接、可写文件和内容变化。"""
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_mode & 0o222
        or (expected and sha(path) != expected)
    ):
        raise ValueError(f"{path.name} 缺失、可写或校验失败")


def load(path: Path) -> Arrays:
    """逐人数据只读入数值和字符串数组，禁止 pickle。"""
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def model_files(runs: Path) -> dict[str, list[Path]]:
    """只列终考用的五个主模型和六种训练各五折。"""
    parts = folds(runs)
    ensemble = parts[0].folder.parent / "ensemble"
    return {
        "seeds": [ensemble / f"model-{i}.safetensors" for i in range(5)],
        **{
            k: [weight_path(audit_root(runs), part, k) for part in parts]
            for k in TRAINING
        },
    }


def predictions(records: Arrays, models: dict[str, list[Path]]) -> Arrays:
    """仅对有早搏者预测，空行保留零并由缺失标记区分。"""
    yes = records["has_pvc"]
    result = {}
    for name, paths in models.items():
        x = records["x"][yes]
        if name == "pvc":
            x[:, 8:] = 0
        p = np.zeros((len(yes), 5, 48), dtype=np.float32)
        for i, path in enumerate(paths):
            p[yes, i] = predict(path, x)
        result[name] = p
    return result


def checkout(freezing: bool) -> str:
    """命令必须运行在当前源码对应的干净仓库，打开时只允许多出冻结文件。"""

    def git(*args: str) -> str:
        """只读查询当前工作副本，保留状态输出的前导空格。"""
        return subprocess.check_output(["git", *args], text=True).rstrip("\n")

    root = Path(git("rev-parse", "--show-toplevel"))
    if (
        Path.cwd() != root
        or Path(__file__).resolve() != root / "src/percuss/study/exam.py"
    ):
        raise ValueError("请从实际加载的源码仓库根目录运行")
    changes = git("status", "--porcelain", "--untracked-files=all")
    if changes and (freezing or changes != "?? study/frozen.json"):
        raise ValueError("工作区不干净，拒绝冻结或打开")
    return git("rev-parse", "HEAD")


def manifest(
    commit: str,
    runs: Path,
    models: dict[str, list[Path]],
    calibration: Path,
    train: Path,
    rehearsal: bool,
) -> dict:
    """每一步重建文件清单，增删代码、换权重和换依赖都能检出。"""
    paths = [Path("uv.lock"), Path("pyproject.toml")]
    for folder in ("src", "study"):
        for path in sorted(Path(folder).rglob("*")):
            if (
                "__pycache__" in path.parts
                or path.name == ".DS_Store"
                or path == Path("study/frozen.json")
            ):
                continue
            if path.is_symlink():
                raise ValueError("冻结的源码目录不能包含链接")
            if path.is_file():
                paths.append(path)
    model_paths = [p for group in models.values() for p in group] + [calibration, train]
    if rehearsal:
        model_paths.append(runs / "rehearsal/sources.json")
    return {
        "commit": commit,
        "rehearsal": rehearsal,
        "physics": PHYSICS_VERSION,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": dict(
            sorted((d.metadata["Name"], d.version) for d in distributions())
        ),
        "source_sha256": {str(p): sha(p) for p in paths},
        "run_sha256": {str(p.relative_to(runs)): sha(p) for p in model_paths},
    }


def calibration_file(path: Path, n: int) -> Calibration:
    """正式终考只读已选定的双心跳校准，演练读另一半病人的独立文件。"""
    z = load(path)
    if (
        not z["use_sinus"]
        or z["strength"] != 2
        or str(z["physics_version"]) != PHYSICS_VERSION
        or z["patients"] != n
    ):
        raise ValueError("校准文件的训练配置不符")
    return Calibration(
        float(z["intercept"]), float(z["slope"]), float(z["temperature"]), z["weights"]
    )


def freeze_fit(
    data: Path,
    train: Path,
    calibration: Path,
    models: dict[str, list[Path]],
    rehearsal: bool,
) -> None:
    """拟合资料与真实考试分离，演练不打开正式校准文件。"""
    records = cohort(data, rehearsal)
    records.update(predictions(records, models))
    keep = records["has_pvc"] & records["has_sinus"]
    train.parent.mkdir(parents=True, exist_ok=True)
    if rehearsal:
        c = fit(
            records["seeds"][keep].mean(axis=1, dtype=float),
            records["left"][keep],
            records["site"][keep],
        )
        seal(
            calibration,
            {
                **vars(c),
                "use_sinus": True,
                "strength": 2,
                "physics_version": PHYSICS_VERSION,
                "patients": keep.sum(),
            },
            arrays=True,
        )
    calibration_file(calibration, int(keep.sum()))
    seal(train, records, arrays=True)


def stamp(path: Path, **fields: object) -> None:
    """所有起止、失败与重试记录使用 UTC 时间。"""
    seal(path, {"time": datetime.now(UTC).isoformat(), **fields})


def attempt(directory: Path, step: str, note: str, fingerprint: str) -> Path:
    """只允许在有明确失败记录时附说明再试，竞争同一次操作时只有一方能创建目录。"""
    if (directory / "scoring.json").exists():
        raise ValueError("评分已经开始，禁止再次打开")
    if (directory / "extracted.json").exists() != (step == "score"):
        raise ValueError("必须先成功取一次心跳，不能重复提取")
    n = 1
    while True:
        target = directory / f"{step}-{n:03}"
        if not target.exists():
            break
        if not (target / "failed.json").is_file():
            raise ValueError("此步已完成或仍在进行，不能重开")
        n += 1
    if n > 1 and not note.strip():
        raise ValueError("修好后重试必须用 --retry-note 写明改动")
    target.mkdir(mode=0o700)
    stamp(
        target / "started.json",
        step=step,
        number=n,
        change=note,
        frozen_sha256=fingerprint,
    )
    return target


def open_step(
    directory: Path,
    step: str,
    note: str,
    fingerprint: str,
    checks: dict[str, str],
    train: Arrays,
    models: dict[str, list[Path]],
    calibration: Calibration,
    rehearsal: bool,
) -> None:
    """只在标记之后读本步材料，正式评分标记之后的任何异常都不能重试。"""
    history = directory / "study"
    history.mkdir(mode=0o700, exist_ok=True)
    if history.is_symlink():
        raise ValueError("拒绝把逐人结果写到链接目录")
    extracted = history / "extracted.json"
    target = attempt(history, step, note, fingerprint)
    source = directory / (WAVES if step == "extract" else DIAGNOSIS)
    try:
        if step == "extract":
            verify_source(source, checks)
            data = extract(source, train["ids"], rehearsal)
        else:
            read_only(extracted)
            record = json.loads(extracted.read_text())
            if record["frozen_sha256"] != fingerprint:
                raise ValueError("取心跳后冻结记录有变化")
            heart = history / "beats.npz"
            read_only(heart, record["sha256"])
            data = load(heart)
            verify_source(source, checks)
            truth = diagnoses(source, data["ids"])
            return grade(
                history,
                target,
                fingerprint,
                record["sha256"],
                data,
                truth,
                train,
                models,
                calibration,
            )
    except Exception as error:
        if (history / "scoring.json").exists():
            raise
        reason = str(error) if type(error) is ValueError else type(error).__name__
        stamp(target / "failed.json", reason=reason)
        raise
    digest = seal(history / "beats.npz", data, arrays=True)
    stamp(extracted, sha256=digest, frozen_sha256=fingerprint)
    print("取心跳完成。尚未读取诊断表。")


def verify_source(path: Path, checks: dict[str, str]) -> None:
    """只校验当前步骤的只读文件。"""
    read_only(path)
    if not matches(path, checks[path.name]):
        raise ValueError("本步来源文件校验失败")


def grade(
    history: Path,
    target: Path,
    fingerprint: str,
    beat_hash: str,
    data: Arrays,
    truth: Arrays,
    train: Arrays,
    models: dict[str, list[Path]],
    calibration: Calibration,
) -> None:
    """先独占写入不可重试的评分标记，后续错误只保留现场。"""
    stamp(history / "scoring.json", frozen_sha256=fingerprint, attempt=target.name)
    hashes = {
        "beats.npz": beat_hash,
        "labels.npz": seal(history / "labels.npz", truth, arrays=True),
    }
    raw = predictions(data, models)
    hashes["raw.npz"] = seal(history / "raw.npz", raw, arrays=True)
    summary, individual = score(train, {**data, **truth, **raw}, calibration)
    hashes["individual.npz"] = seal(history / "individual.npz", individual, arrays=True)
    digest = seal(Path("study/results.json"), summary)
    stamp(history / "completed.json", sha256=hashes, summary_sha256=digest)
    print("评分完成，汇总见 study/results.json。")


def run(step: str, data: Path, runs: Path, rehearsal: bool, note: str) -> None:
    """正式入口的目录固定，演练只有独立目录和 42 人名单，不能指定其他锁定组。"""
    if step not in ("freeze", "extract", "score"):
        raise ValueError("只能冻结、取心跳或评分")
    commit = checkout(step == "freeze")
    frozen = Path("study/frozen.json")
    if step != "freeze":
        read_only(frozen)
        if json.loads(frozen.read_text())["rehearsal"] != rehearsal:
            raise ValueError("演练和正式终考不能共用冻结记录")
    models = model_files(runs)
    demo = runs / "rehearsal"
    if rehearsal and (
        demo.is_symlink()
        or (demo / "locked").is_symlink()
        or Path.cwd() != demo / "clone"
    ):
        raise ValueError("只能在独立演练副本中运行假考试")
    fit_dir = demo / "fit" if rehearsal else runs / "study-fit" / commit
    train = fit_dir / "train.npz"
    calibration = (
        fit_dir if rehearsal else models["seeds"][0].parent
    ) / "calibration.npz"
    if step == "freeze":
        freeze_fit(data, train, calibration, models, rehearsal)
    value = manifest(commit, runs, models, calibration, train, rehearsal)
    if step == "freeze":
        if commit != checkout(True):
            raise ValueError("冻结时提交发生变化")
        seal(frozen, value)
        print("已冻结，尚未打开考试资料。")
        return
    if json.loads(frozen.read_text()) != value:
        raise ValueError("冻结文件、提交或依赖校验失败")
    if rehearsal:
        directory = demo / "locked"
        checks = json.loads((demo / "sources.json").read_text())
        if any(checks[k] == v["md5"] for k, v in SOURCES["otva"].items()):
            raise ValueError("演练不能使用正式来源")
    else:
        directory = Path.home() / ".local/share/percuss-locked"
        checks = {k: v["md5"] for k, v in SOURCES["otva"].items()}
    open_step(
        directory,
        step,
        note,
        sha(frozen),
        checks,
        load(train),
        models,
        calibration_file(calibration, 40 if rehearsal else 80),
        rehearsal,
    )
