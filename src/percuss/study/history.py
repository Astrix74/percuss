"""记录每次打开和重新冻结，发生中断时恢复原尝试及已保存的心跳。"""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from percuss.study import files
from percuss.study.files import Arrays


def unlocked(history: Path) -> None:
    """评分标记一旦写下，连改程序和重取心跳也不能再用来开考。"""
    if (history / "scoring.json").exists():
        raise ValueError("评分已经开始，禁止再次打开")


def archive(history: Path, frozen: Path, first: Path) -> list[str]:
    """从首次冻结逐份核对替换关系。换工作副本也必须接着最后一份记录。"""
    files.read_only(first)
    current = files.sha(frozen)
    initial = files.sha(first)
    versions = sorted(history.glob("frozen-*.json"))
    if not versions:
        if current != initial:
            raise ValueError("首次冻结记录校验失败")
        versions = [history / "frozen-001.json"]
        files.publish(versions[0], json.loads(first.read_text()))
    hashes = []
    for i, path in enumerate(versions, 1):
        files.read_only(path)
        record = json.loads(path.read_text())
        if path.name != f"frozen-{i:03}.json" or (
            hashes and record.get("replaces_sha256") != hashes[-1]
        ):
            raise ValueError("旧冻结记录校验失败")
        hashes.append(files.sha(path))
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
    files.read_only(pending)
    value = json.loads(pending.read_text())
    digest = files.sha(pending)
    first = json.loads((history / "frozen-001.json").read_text())
    for key in ("fit_commit", "fit_sha256", "run_sha256", "rehearsal"):
        if value.get(key) != first.get(key):
            raise ValueError("待恢复的冻结记录与首次冻结不符")
    previous = value["replaces_sha256"]
    current = files.sha(frozen)
    if current not in (previous, digest):
        raise ValueError("重新冻结中断前的冻结记录不符")
    if hashes[-1] == previous:
        files.publish(history / f"frozen-{len(hashes) + 1:03}.json", value)
        hashes.append(digest)
    elif hashes[-1] != digest or len(hashes) < 2 or hashes[-2] != previous:
        raise ValueError("重新冻结记录与锁定组留档不符")
    if current != digest:
        # 临时文件放在仓库内被忽略的 runs/，被强制结束也不会弄脏源码目录。
        staging = frozen.parent.parent / "runs"
        staging.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=staging) as folder:
            tmp = Path(folder) / "frozen.json"
            if files.seal(tmp, value) != digest:
                raise ValueError("重新冻结原件校验失败")
            tmp.replace(frozen)
            files.sync_directory(frozen.parent)
    pending.unlink()
    files.sync_directory(history)


def refreeze(
    history: Path, frozen: Path, hashes: list[str], value: dict, note: str
) -> None:
    """保留原件，先封存新版本，再原子替换工作副本里的冻结记录。"""
    unlocked(history)
    if not note.strip():
        raise ValueError("重新冻结必须用 --retry-note 写明改动")
    replacement = files.timed(**value, replaces_sha256=hashes[-1], change=note)
    files.publish(history / "refreeze.pending", replacement)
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
    files.sync_directory(directory)
    digest = files.seal(target / "frozen.json", json.loads(frozen.read_text()))
    files.read_only(frozen, digest)
    files.stamp(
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
    files.read_only(receipt)
    record = json.loads(receipt.read_text())
    if record["frozen_sha256"] not in hashes or not re.fullmatch(
        r"(?:re)?extract-\d+", record["attempt"]
    ):
        raise ValueError("取心跳记录不属于本次考试")
    original = history / record["attempt"]
    files.read_only(original / "frozen.json", record["frozen_sha256"])
    files.read_only(original / "succeeded.json", files.sha(receipt))
    heart = history / "beats.npz"
    files.read_only(heart, record["sha256"])
    return record, files.load(heart)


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
    digest = files.seal(target / "beats.npz", data, arrays=True)
    files.publish(
        target / "prepared.json",
        files.timed(
            sha256=digest,
            frozen_sha256=files.sha(target / "frozen.json"),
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
    files.read_only(prepared)
    record = json.loads(prepared.read_text())
    if record["attempt"] != target.name:
        raise ValueError("心跳凭据与本次尝试不符")
    files.read_only(target / "frozen.json", record["frozen_sha256"])
    new = target / "beats.npz"
    active = history / "beats.npz"
    files.read_only(new if new.exists() else active, record["sha256"])
    if target.name.startswith("reextract-"):
        name = record["previous_attempt"]
        if not re.fullmatch(r"(?:re)?extract-\d+", name) or name == target.name:
            raise ValueError("重取心跳的原尝试编号不符")
        old = history / name
        original = old / "succeeded.json"
        files.read_only(original)
        for filename, digest in (
            ("beats.npz", record["previous_sha256"]),
            ("extracted.json", files.sha(original)),
        ):
            source, dest = history / filename, old / filename
            if dest.exists():
                files.read_only(dest, digest)
            else:
                files.read_only(source, digest)
                source.rename(dest)
                files.sync_directory(old)
                files.sync_directory(history)
    if new.exists():
        if active.exists():
            raise ValueError("不能覆盖未归档的心跳")
        new.rename(active)
        files.sync_directory(history)
        files.sync_directory(target)
    files.read_only(active, record["sha256"])
    receipt = history / "extracted.json"
    if receipt.exists():
        files.read_only(receipt, files.sha(prepared))
    else:
        files.publish(receipt, record)
    prepared.rename(target / "succeeded.json")
    files.sync_directory(target)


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
            if match[1] == "score" or files.sha(target / "frozen.json") not in hashes:
                raise ValueError("中断的提取记录不属于本次考试")
            if not (target / "resumed.json").exists():
                files.publish(
                    target / "resumed.json",
                    files.timed(reason="中断", action="补齐心跳凭据", change=note),
                )
            finish_beats(history, target)
            restored = match[1]
            print("已补齐中断前封存的心跳和凭据，没有重读压缩包。")
        else:
            files.publish(
                target / "failed.json", files.timed(reason="中断", details=[])
            )
    return restored
