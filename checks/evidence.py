"""只读核对演练的冻结记录、重试凭据和评分结果，供检查命令使用。"""

import json
import signal
from pathlib import Path

import numpy as np
from report import Check, report

from percuss.audit.controls import TRAINING
from percuss.data.pilot import pilot_ids
from percuss.study.files import load, read_only, sha


def check_history(demo: Path, manifest_hash: str) -> bool:
    """逐份核对重新冻结的由来、每次尝试的原件和新旧心跳。"""
    history = demo / "locked/study"
    first = demo / "fit/initial.json"
    read_only(first)
    baseline = json.loads(first.read_text())
    digest = sha(first)
    times = []
    commits = set()
    attempts = (
        ("extract-001",),
        ("extract-002", "extract-003"),
        ("reextract-001", "score-001", "score-002"),
        ("score-003",),
    )
    for i, steps in enumerate(attempts, 1):
        version = history / f"frozen-{i:03}.json"
        read_only(version)
        frozen = json.loads(version.read_text())
        if i == 1 and sha(version) != digest:
            return False
        if i > 1 and (frozen["replaces_sha256"] != digest or not frozen["change"]):
            return False
        for key in ("fit_commit", "fit_sha256", "run_sha256"):
            if frozen[key] != baseline[key]:
                return False
        commits.add(frozen["commit"])
        times.append(frozen["time"])
        digest = sha(version)
        for step in steps:
            folder = history / step
            read_only(folder / "frozen.json", digest)
            read_only(folder / "started.json")
            start = json.loads((folder / "started.json").read_text())
            if start["frozen_sha256"] != digest:
                return False
            times.append(start["time"])
            if step != "score-003":
                name = (
                    "succeeded.json"
                    if step in ("extract-003", "reextract-001")
                    else "failed.json"
                )
                read_only(folder / name)
                times.append(json.loads((folder / name).read_text())["time"])
    for name in ("scoring.json", "completed.json"):
        read_only(history / name)
        times.append(json.loads((history / name).read_text())["time"])
    original = history / "extract-003"
    read_only(original / "extracted.json", sha(original / "succeeded.json"))
    read_only(history / "extracted.json", sha(history / "reextract-001/succeeded.json"))
    old = json.loads((original / "extracted.json").read_text())
    new = json.loads((history / "extracted.json").read_text())
    read_only(original / "beats.npz", old["sha256"])
    read_only(history / "beats.npz", new["sha256"])
    scoring = json.loads((history / "scoring.json").read_text())
    return (
        times == sorted(times)
        and len(commits) == 4
        and digest == manifest_hash == scoring["frozen_sha256"]
        and scoring["attempt"] == "score-003"
        and old["sha256"] == new["previous_sha256"]
        and new["changed_people"] == 0
        and new["frozen_sha256"] == sha(history / "frozen-003.json")
        and not (history / "reextract-002").exists()
    )


def check_fixtures(history: Path, rows: dict[str, np.ndarray]) -> bool:
    """确认两次格式错误留下了私有明细，三位假考试病人按协议参加指定分析。"""
    exam = rows["exam"]
    for step, category in (("extract-001", "记录缺数值"), ("score-002", "部位未知")):
        failed = json.loads((history / step / "failed.json").read_text())
        if len(failed["details"]) != 1 or failed["details"][0]["category"] != category:
            return False
        selected = exam & (rows["ids"] == failed["details"][0]["id"])
        if selected.sum() != 1:
            return False
        if step == "extract-001":
            if rows["has_pvc"][selected].any() or rows["x"][selected].any():
                return False
        elif (
            not (rows["site"][selected] == -1).all()
            or not rows["has_sinus"][selected].all()
        ):
            return False
    single = exam & rows["has_pvc"] & ~rows["has_sinus"]
    return single.sum() == 1 and not rows["x"][single, 8:].any()


def check(runs: Path) -> bool:
    """仅检查演练目录的标记、哈希、试验组拆分和汇总，不接收锁定组路径。"""
    demo = runs / "rehearsal"
    history = demo / "locked/study"
    checks = []
    try:
        evidence = json.loads((demo / "evidence.json").read_text())
        actions = evidence["steps"]
        ok = all(
            actions[k]["code"] == 0
            for k in (
                "freeze",
                "refreeze_record",
                "extract",
                "refreeze_limit",
                "reextract",
                "refreeze_site",
                "score",
            )
        )
        refused = all(
            actions[k]["code"] != 0
            for k in (
                "dirty",
                "early_score",
                "repeat_extract",
                "changed_file",
                "changed_beats",
                "missing_note",
                "interrupted_note",
                "bad_record",
                "bad_site",
                "refreeze_note",
                "reextract_note",
                "missing_score_note",
                "changed_fit",
                "changed_calibration",
                "stale",
                "after_score",
                "after_refreeze",
                "after_reextract",
                "after_extract",
            )
        )
        checks.extend(
            [
                Check("演练冻结、取心跳和评分", int(ok), "=", 1),
                Check("拒绝脏工作区、越序、重开和文件改动", int(refused), "=", 1),
            ]
        )
        failure = json.loads((history / "extract-002/failed.json").read_text())
        retry = json.loads((history / "extract-003/started.json").read_text())
        recovered = (
            actions["interrupted"]["code"] == -signal.SIGKILL
            and failure["reason"] == "中断"
            and bool(retry["change"])
        )
        checks.append(Check("取心跳中断留档、附说明重试", int(recovered), "=", 1))
        frozen = demo / "clone/study/frozen.json"
        read_only(frozen, evidence["frozen"])
        manifest = json.loads(frozen.read_text())
        for name, h in manifest["source_sha256"].items():
            if sha(demo / "clone" / name) != h:
                raise ValueError("演练源码有变化")
        for name, h in manifest["run_sha256"].items():
            if sha(runs / name) != h:
                raise ValueError("演练模型或拟合资料有变化")
        checks.append(
            Check("演练副本与冻结记录一致", int(manifest["rehearsal"]), "=", 1)
        )
        for name, h in evidence["sha256"].items():
            read_only(demo / name, h)
        completed = json.loads((history / "completed.json").read_text())
        for name in ("beats.npz", "labels.npz", "raw.npz", "individual.npz"):
            read_only(history / name, completed["sha256"][name])
        read_only(demo / "results/results.json", completed["summary_sha256"])
        read_only(demo / "clone/study/results.json", completed["summary_sha256"])
        checks.append(
            Check(
                "冻结替换、尝试原件、新旧心跳和评分标记",
                int(check_history(demo, evidence["frozen"])),
                "=",
                1,
            )
        )
        z = load(demo / "inputs/patients.npz")
        if list(z["ids"]) != sorted(pilot_ids(), key=int) or not all(
            z[k].shape == (84, 5, 48) for k in ("seeds", *TRAINING)
        ):
            raise ValueError("演练输入不完整")
        checks.append(
            Check(
                "缺数值、缺正常心跳与部位未知的处理",
                int(check_fixtures(history, z)),
                "=",
                1,
            )
        )
        train = ~z["exam"] & z["has_pvc"] & z["has_sinus"]
        checks.extend(
            [
                Check("拟合组双心跳人数", int(train.sum()), "=", 40),
                Check("假终考人数", int(z["exam"].sum()), "=", 42),
            ]
        )
        summary = json.loads((demo / "results/results.json").read_text())
        checks.append(
            Check("假终考敏感性分析人数", summary["sensitivity"]["n"], "=", 42)
        )
    except (ValueError, KeyError, OSError, IndexError, TypeError):
        print("演练证据缺失或校验失败")
        checks.append(Check("演练记录完整", 0, "=", 1))
    return report("study", runs, checks)
