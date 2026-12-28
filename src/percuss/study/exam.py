"""冻结研究输入，分两步打开。开考凭据随原始文件保存，换工作副本也不会重置。"""

import fcntl
import hashlib
import json
import os
import platform
import re
import subprocess
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from percuss.audit.mismatch import TRAINING, weight_path
from percuss.audit.worlds import audit_root, folds, predict
from percuss.data.fetch import SOURCES, matches
from percuss.infer.calibrate import Calibration, fit
from percuss.physics.simulation import PHYSICS_VERSION
from percuss.study.records import (
    DIAGNOSIS,
    WAVES,
    Problems,
    cohort,
    diagnoses,
    extract,
    partition,
    pilot_table,
)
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
        os.fchmod(stream.fileno(), 0o400)
        os.fsync(stream.fileno())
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


def sync_directory(path: Path) -> None:
    """先确认目录已记下文件名，再进行依赖这次改名的下一步。"""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path: Path, content: dict) -> None:
    """只把完整的只读凭据放到正式位置。中断留下的临时文件不参与判断。"""
    with TemporaryDirectory(dir=path.parent, prefix=".writing-") as folder:
        staged = Path(folder) / path.name
        seal(staged, content)
        os.link(staged, path)
        sync_directory(path.parent)


def timed(**fields: object) -> dict:
    """所有起止、失败与重试记录使用 UTC 时间。"""
    return {"time": datetime.now(UTC).isoformat(), **fields}


def stamp(path: Path, **fields: object) -> None:
    """开始标记从创建那一刻起就有效，写完并同步后才允许读数据或评分。"""
    seal(path, timed(**fields))
    sync_directory(path.parent)


def unlocked(history: Path) -> None:
    """评分标记一旦写下，连改程序和重取心跳也不能再用来开考。"""
    if (history / "scoring.json").exists():
        raise ValueError("评分已经开始，禁止再次打开")


def archive(history: Path, frozen: Path, first: Path) -> list[str]:
    """从首次冻结逐份核对替换关系。换工作副本也必须接着最后一份记录。"""
    read_only(first)
    current = sha(frozen)
    initial = sha(first)
    versions = sorted(history.glob("frozen-*.json"))
    if not versions:
        if current != initial:
            raise ValueError("首次冻结记录校验失败")
        versions = [history / "frozen-001.json"]
        publish(versions[0], json.loads(first.read_text()))
    hashes = []
    for i, path in enumerate(versions, 1):
        read_only(path)
        record = json.loads(path.read_text())
        if path.name != f"frozen-{i:03}.json" or (
            hashes and record.get("replaces_sha256") != hashes[-1]
        ):
            raise ValueError("旧冻结记录校验失败")
        hashes.append(sha(path))
    if hashes[0] != initial:
        raise ValueError("首次冻结记录与锁定组留档不符")
    if (history / "refreeze.pending").exists():
        finish_refreeze(history, frozen, hashes)
    elif hashes[-1] != current:
        raise ValueError("冻结记录与锁定组留档不符")
    return hashes


def finish_refreeze(history: Path, frozen: Path, hashes: list[str]) -> None:
    """先归档再替换工作副本。只有留有同一份待安装原件，才允许补完这两步。"""
    pending = history / "refreeze.pending"
    read_only(pending)
    value = json.loads(pending.read_text())
    digest = sha(pending)
    first = json.loads((history / "frozen-001.json").read_text())
    for key in ("fit_commit", "fit_sha256", "run_sha256", "rehearsal"):
        if value.get(key) != first.get(key):
            raise ValueError("待恢复的冻结记录与首次冻结不符")
    previous = value["replaces_sha256"]
    current = sha(frozen)
    if current not in (previous, digest):
        raise ValueError("重新冻结中断前的冻结记录不符")
    if hashes[-1] == previous:
        publish(history / f"frozen-{len(hashes) + 1:03}.json", value)
        hashes.append(digest)
    elif hashes[-1] != digest or len(hashes) < 2 or hashes[-2] != previous:
        raise ValueError("重新冻结记录与锁定组留档不符")
    if current != digest:
        # 临时文件放在仓库内被忽略的 runs/，被强制结束也不会弄脏源码目录。
        staging = frozen.parent.parent / "runs"
        staging.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=staging) as folder:
            tmp = Path(folder) / "frozen.json"
            if seal(tmp, value) != digest:
                raise ValueError("重新冻结原件校验失败")
            tmp.replace(frozen)
            sync_directory(frozen.parent)
    pending.unlink()
    sync_directory(history)


def refreeze(
    history: Path, frozen: Path, hashes: list[str], value: dict, note: str
) -> None:
    """保留原件，先封存新版本，再原子替换工作副本里的冻结记录。"""
    unlocked(history)
    if not note.strip():
        raise ValueError("重新冻结必须用 --retry-note 写明改动")
    replacement = timed(**value, replaces_sha256=hashes[-1], change=note)
    publish(history / "refreeze.pending", replacement)
    finish_refreeze(history, frozen, hashes)
    print("已重新冻结，原记录和已取的心跳均保留。")


def attempt(directory: Path, step: str, note: str, frozen: Path) -> Path:
    """每次尝试保留当时的完整冻结记录。失败或主动重取都要说明。"""
    unlocked(directory)
    if (directory / "extracted.json").exists() != (step != "extract"):
        raise ValueError("必须先成功取一次心跳，不能重复提取")
    n = 1
    while True:
        target = directory / f"{step}-{n:03}"
        if not target.exists():
            break
        if not (target / "failed.json").is_file() and not (
            step == "reextract" and (target / "succeeded.json").is_file()
        ):
            raise ValueError("此步已完成或仍在进行，不能重开")
        n += 1
    if (n > 1 or step == "reextract") and not note.strip():
        raise ValueError("重试或重取必须用 --retry-note 写明改动")
    target.mkdir(mode=0o700)
    sync_directory(directory)
    digest = seal(target / "frozen.json", json.loads(frozen.read_text()))
    read_only(frozen, digest)
    stamp(
        target / "started.json",
        step=step,
        number=n,
        change=note,
        frozen_sha256=digest,
    )
    return target


def previous_beats(history: Path, hashes: list[str]) -> tuple[dict, Arrays]:
    """沿用旧心跳时，核对当时的冻结记录、提取凭据和心跳文件。"""
    receipt = history / "extracted.json"
    read_only(receipt)
    record = json.loads(receipt.read_text())
    if record["frozen_sha256"] not in hashes or not re.fullmatch(
        r"(?:re)?extract-\d+", record["attempt"]
    ):
        raise ValueError("取心跳记录不属于本次考试")
    original = history / record["attempt"]
    read_only(original / "frozen.json", record["frozen_sha256"])
    read_only(original / "succeeded.json", sha(receipt))
    heart = history / "beats.npz"
    read_only(heart, record["sha256"])
    return record, load(heart)


def save_beats(
    history: Path, target: Path, data: Arrays, previous: tuple[dict, Arrays] | None
) -> None:
    """先写好新心跳，再把旧文件和凭据改名保存在原来的尝试目录。"""
    change = {}
    if previous is not None:
        record, old = previous
        if not np.array_equal(old["ids"], data["ids"]):
            raise ValueError("重取心跳的名单与上一次不同")
        changed = (old["has_pvc"] != data["has_pvc"]) | (
            old["has_sinus"] != data["has_sinus"]
        )
        changed |= np.any(old["x"] != data["x"], axis=(1, 2))
        change = {
            "changed_people": int(changed.sum()),
            "previous_sha256": record["sha256"],
            "previous_attempt": record["attempt"],
        }
    digest = seal(target / "beats.npz", data, arrays=True)
    publish(
        target / "prepared.json",
        timed(
            sha256=digest,
            frozen_sha256=sha(target / "frozen.json"),
            attempt=target.name,
            **change,
        ),
    )
    finish_beats(history, target)
    if previous is not None:
        print(f"重取后有 {change['changed_people']} 人的心跳发生变化。")
    print("取心跳完成。尚未读取诊断表。")


def finish_beats(history: Path, target: Path) -> None:
    """按已封存的凭据逐步改名。每一步都能在改名前或改名后继续。"""
    prepared = target / "prepared.json"
    read_only(prepared)
    record = json.loads(prepared.read_text())
    if record["attempt"] != target.name:
        raise ValueError("心跳凭据与本次尝试不符")
    read_only(target / "frozen.json", record["frozen_sha256"])
    new = target / "beats.npz"
    active = history / "beats.npz"
    read_only(new if new.exists() else active, record["sha256"])
    if target.name.startswith("reextract-"):
        name = record["previous_attempt"]
        if not re.fullmatch(r"(?:re)?extract-\d+", name) or name == target.name:
            raise ValueError("重取心跳的原尝试编号不符")
        old = history / name
        original = old / "succeeded.json"
        read_only(original)
        for filename, digest in (
            ("beats.npz", record["previous_sha256"]),
            ("extracted.json", sha(original)),
        ):
            source, dest = history / filename, old / filename
            if dest.exists():
                read_only(dest, digest)
            else:
                read_only(source, digest)
                source.rename(dest)
                sync_directory(old)
                sync_directory(history)
    if new.exists():
        if active.exists():
            raise ValueError("不能覆盖未归档的心跳")
        new.rename(active)
        sync_directory(history)
        sync_directory(target)
    read_only(active, record["sha256"])
    receipt = history / "extracted.json"
    if receipt.exists():
        read_only(receipt, sha(prepared))
    else:
        publish(receipt, record)
    prepared.rename(target / "succeeded.json")
    sync_directory(target)


def recover_attempts(history: Path, hashes: list[str], note: str) -> str | None:
    """仅由持有独占锁的命令调用。已备齐的心跳只补凭据，其他中断保留现场。"""
    unlocked(history)
    restored = None
    for target in sorted(history.iterdir()):
        match = re.fullmatch(r"(extract|reextract|score)-\d+", target.name)
        if not match:
            continue
        if target.is_symlink() or not target.is_dir():
            raise ValueError("尝试目录无效")
        if (target / "failed.json").is_file() or (target / "succeeded.json").is_file():
            continue
        prepared = target / "prepared.json"
        if prepared.exists():
            if match[1] == "score" or sha(target / "frozen.json") not in hashes:
                raise ValueError("中断的提取记录不属于本次考试")
            if not (target / "resumed.json").exists():
                publish(
                    target / "resumed.json",
                    timed(reason="中断", action="补齐心跳凭据", change=note),
                )
            finish_beats(history, target)
            restored = match[1]
            print("已补齐中断前封存的心跳和凭据，没有重读压缩包。")
        else:
            publish(target / "failed.json", timed(reason="中断", details=[]))
    return restored


def open_step(
    directory: Path,
    step: str,
    note: str,
    frozen: Path,
    hashes: list[str],
    checks: dict[str, str],
    train: Arrays,
    models: dict[str, list[Path]],
    calibration: Calibration,
    rehearsal: bool,
) -> None:
    """只在标记之后读本步材料，正式评分标记之后的任何异常都不能重试。"""
    history = directory / "study"
    target = attempt(history, step, note, frozen)
    category = "已取心跳校验失败"
    try:
        old = previous_beats(history, hashes) if step != "extract" else None
        source = directory / (DIAGNOSIS if step == "score" else WAVES)
        category = "诊断表校验失败" if step == "score" else "压缩包校验失败"
        verify_source(source, checks)
        if step != "score":
            category = "压缩包读取或格式异常"
            data = extract(source, train["ids"], rehearsal)
            category = "心跳核对或保存失败"
            save_beats(history, target, data, old)
            return
        assert old is not None
        record, data = old
        category = "诊断表读取或格式异常"
        truth = diagnoses(source, data["ids"])
    except Exception as error:  # noqa: BLE001 任何解析异常都须留档并隐去原文。
        if isinstance(error, Problems):
            details = error.details
        else:
            # 解析器可能把文件名、编号或原始单元格值写进异常，不能原样转发。
            details = [{"category": category, "error": type(error).__name__}]
        failure = Problems(details)
        if (
            not (target / "prepared.json").exists()
            and not (target / "succeeded.json").exists()
        ):
            publish(target / "failed.json", timed(reason=str(failure), details=details))
        raise ValueError(str(failure)) from None
    grade(
        history,
        target,
        hashes[-1],
        record["sha256"],
        data,
        truth,
        train,
        models,
        calibration,
    )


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


def fitting_digest(data: Path, rehearsal: bool) -> str:
    """只汇总拟合者的原始记录和标签，冻结清单中不写编号。"""
    table = pilot_table(data)
    fit_ids = set(partition(table)) if rehearsal else None
    digest = hashlib.sha256()
    for row in table:
        key = row["HospitalID"]
        if fit_ids is None or key in fit_ids:
            digest.update(json.dumps(row, sort_keys=True).encode())
            digest.update(sha(data / "otva/pilot" / f"{key}.csv").encode())
    return digest.hexdigest()


def run(step: str, data: Path, runs: Path, rehearsal: bool, note: str) -> None:
    """首次冻结不接触锁定组。此后只在锁定目录里依次处理重新冻结、提取和评分。"""
    if step not in ("freeze", "refreeze", "extract", "reextract", "score"):
        raise ValueError("只能冻结、取心跳或评分")
    if Path("study/results.json").exists():
        raise ValueError("已有成绩，禁止再次打开")
    commit = checkout(step == "freeze")
    frozen = Path("study/frozen.json")
    demo = runs / "rehearsal"
    if rehearsal and (
        demo.is_symlink()
        or (demo / "locked").is_symlink()
        or Path.cwd() != demo / "clone"
    ):
        raise ValueError("只能在独立演练副本中运行假考试")
    saved = {}
    if step != "freeze":
        read_only(frozen)
        saved = json.loads(frozen.read_text())
        if saved["rehearsal"] != rehearsal:
            raise ValueError("演练和正式终考不能共用冻结记录")
    fit_commit = saved.get("fit_commit", commit)
    if not re.fullmatch(r"[a-f0-9]{40,64}", fit_commit):
        raise ValueError("首次冻结提交编号不符")
    models = model_files(runs)
    fit_dir = demo / "fit" if rehearsal else runs / "study-fit" / fit_commit
    first = fit_dir / "initial.json"
    train = fit_dir / "train.npz"
    calibration = (
        fit_dir if rehearsal else models["seeds"][0].parent
    ) / "calibration.npz"
    if step == "freeze":
        freeze_fit(data, train, calibration, models, rehearsal)
    value = manifest(commit, runs, models, calibration, train, rehearsal)
    value["fit_commit"] = fit_commit
    value["fit_sha256"] = fitting_digest(data, rehearsal)
    if step == "freeze":
        if commit != checkout(True):
            raise ValueError("冻结时提交发生变化")
        value["time"] = datetime.now(UTC).isoformat()
        seal(first, value)
        seal(frozen, value)
        print("已冻结，尚未打开考试资料。")
        return
    read_only(first)
    baseline = json.loads(first.read_text())
    for field in ("fit_commit", "fit_sha256", "run_sha256"):
        if saved[field] != baseline[field] or value[field] != baseline[field]:
            raise ValueError("模型、校准或拟合资料与首次冻结校验失败")
    if rehearsal:
        directory = demo / "locked"
        checks = json.loads((demo / "sources.json").read_text())
        if any(checks[k] == v["md5"] for k, v in SOURCES["otva"].items()):
            raise ValueError("演练不能使用正式来源")
    else:
        directory = Path.home() / ".local/share/percuss-locked"
        checks = {k: v["md5"] for k, v in SOURCES["otva"].items()}
    history = directory / "study"
    history.mkdir(mode=0o700, exist_ok=True)
    if history.is_symlink():
        raise ValueError("拒绝把逐人结果写到链接目录")
    # 跨工作副本互斥，防止重取刚检查完标记，另一进程就开始评分。
    with (history / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        unlocked(history)
        if commit != checkout(False) or json.loads(frozen.read_text()) != saved:
            raise ValueError("操作期间提交或冻结记录发生变化")
        resuming = (history / "refreeze.pending").exists()
        if resuming and step == "refreeze" and not note.strip():
            raise ValueError("重新冻结必须用 --retry-note 写明改动")
        hashes = archive(history, frozen, first)
        if resuming:
            saved = json.loads(frozen.read_text())
            print("已补完上次中断的重新冻结。")
        unchanged = all(saved.get(k) == v for k, v in value.items())
        if step != "refreeze" and not unchanged:
            raise ValueError("冻结文件、提交或依赖校验失败")
        if recover_attempts(history, hashes, note) == step:
            return
        if step == "refreeze":
            if not (resuming and unchanged):
                refreeze(history, frozen, hashes, value, note)
            return
        open_step(
            directory,
            step,
            note,
            frozen,
            hashes,
            checks,
            load(train),
            models,
            calibration_file(calibration, 40 if rehearsal else 80),
            rehearsal,
        )
