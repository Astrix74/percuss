"""只在演练副本运行假考试。检查命令仅复核演练留档，不调用正式打开入口。"""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
from io import StringIO
from pathlib import Path
from typing import TextIO
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from report import Check, report

from percuss.anatomy.sites import DETAILED, PATCH_SITE
from percuss.audit.mismatch import TRAINING
from percuss.data.pilot import pilot_ids
from percuss.signal.beats import choose, read_csv, split
from percuss.signal.prepare import LEADS
from percuss.study.exam import load, read_only, seal, sha
from percuss.study.records import DIAGNOSIS, WAVES, beats, partition, pilot_table


def pvc_only(path: Path) -> str | None:
    """重复试验组本人的早搏，确认分拍程序只能检出早搏。"""
    pvc, sinus = choose(split(read_csv(path)))
    if not pvc or not sinus or pvc.width < 110:
        return None
    beat = np.pad(pvc.median, ((0, 0), (200, 200)), mode="edge")
    recording = np.tile(np.repeat(beat, 2, axis=1), (1, 10))
    text = StringIO()
    np.savetxt(
        text,
        recording.T,
        fmt="%.10g",
        delimiter=",",
        header=",".join(LEADS),
        comments="",
    )
    text.seek(0)
    if beats(text)[1:] == (True, False):
        return text.getvalue()
    return None


def fixtures(data: Path, demo: Path) -> None:
    """用 84 人的 CSV 和诊断表制成原始格式。只创建新文件。"""
    root = demo / "locked"
    root.mkdir(mode=0o700)
    table = pilot_table(data)
    train = set(partition(table))
    pilot = data / "otva/pilot"
    # 先按原始标签划分，再从假考试里找三位原来有双心跳的病人。
    missing, unknown, single, wave = "", "", "", ""
    for row in table:
        key = row["HospitalID"]
        if key in train or not row["Sublocation"]:
            continue
        path = pilot / f"{key}.csv"
        with path.open(encoding="utf-8-sig") as stream:
            if beats(stream)[1:] != (True, True):
                continue
        if not missing:
            missing = key
        elif not unknown:
            unknown = key
            row["Sublocation"] = "演练范围外"
        else:
            signal = pvc_only(path)
            if signal is not None:
                single, wave = key, signal
                break
    if not single:
        raise ValueError("无法生成三种演练记录")
    with ZipFile(root / WAVES, "x", ZIP_DEFLATED, compresslevel=1) as archive:
        for row in table:
            key = row["HospitalID"]
            path = pilot / f"{key}.csv"
            member = f"records/{key}.csv"
            if key == missing:
                header, body = path.read_text(encoding="utf-8-sig").split("\n", 1)
                archive.writestr(member, header + "\n," + body.split(",", 1)[1])
            elif key == single:
                archive.writestr(member, wave)
            else:
                archive.write(path, member)
    fields = ["HospitalID", "LeftRight", "Sublocation"]
    sheet = []
    for i, values in enumerate(
        [fields, *[[row[k] for k in fields] for row in table]], 1
    ):
        cells = [
            f'<c r="{col}{i}" t="inlineStr"><is><t>{escape(v)}</t></is></c>'
            for col, v in zip("ABC", values, strict=True)
        ]
        sheet.append("<row>" + "".join(cells) + "</row>")
    # 写完整工作簿，既能用正式读取器验证，也可交给其他工具独立核对。
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package = "http://schemas.openxmlformats.org/package/2006"
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    with ZipFile(root / DIAGNOSIS, "x", ZIP_DEFLATED) as book:
        book.writestr(
            "[Content_Types].xml",
            f'<Types xmlns="{package}/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            "</Types>",
        )
        for path, kind, target in (
            ("_rels/.rels", "officeDocument", "xl/workbook.xml"),
            ("xl/_rels/workbook.xml.rels", "worksheet", "worksheets/sheet1.xml"),
        ):
            book.writestr(
                path,
                f'<Relationships xmlns="{package}/relationships">'
                f'<Relationship Id="rId1" Type="{rel}/{kind}" Target="{target}"/>'
                "</Relationships>",
            )
        book.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'
            '<sheet name="Diagnosis" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        book.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            + "".join(sheet)
            + "</sheetData></worksheet>",
        )
    checks = {}
    for name in (WAVES, DIAGNOSIS):
        path = root / name
        path.chmod(0o400)
        with path.open("rb") as stream:
            checks[name] = hashlib.file_digest(stream, "md5").hexdigest()
    seal(demo / "sources.json", checks)


def export(demo: Path) -> dict[str, str]:
    """独立复算只需 inputs，拟合参数、逐人结果和汇总另存到 results。"""
    inputs = demo / "inputs"
    results = demo / "results"
    for folder in (inputs, results):
        folder.mkdir(mode=0o700)
    root = demo / "locked/study"
    train = load(demo / "fit/train.npz")
    test = {
        k: v
        for name in ("beats", "labels", "raw")
        for k, v in load(root / f"{name}.npz").items()
    }
    rows = {k: np.concatenate([train[k], test[k]]) for k in train}
    rows["exam"] = np.repeat([False, True], 42)
    order = np.argsort(rows["ids"].astype(int))
    seal(inputs / "patients.npz", {k: v[order] for k, v in rows.items()}, arrays=True)
    seal(
        inputs / "sites.npz",
        {"patch_site": PATCH_SITE, "detailed": DETAILED},
        arrays=True,
    )
    (inputs / "README.md").write_text("""# 独立评分的输入

用 numpy.load(..., allow_pickle=False) 读取 patients.npz。第一维统一为 84 人，按编号数值升序。ids 是编号，exam 为真表示假考试，为假表示拟合。left 表示左侧，site 为部位编号，−1 为空。x 是 16 × 40，前八路早搏，后八路正常心跳，每组为 I、II、V1 至 V6。has_pvc、has_sinus 分别表示检出，未检出填零。

seeds 是五个正式种子的未校准概率，x0、x1、x2、x3、pvc、body 是六种训练对应的五折概率。形状均为 84 × 5 × 48，种子或折号从 0 开始。缺早搏时整行填零，敏感性分析请按协议填拟合组比例。

sites.npz 中 patch_site 把分块映射到部位，detailed 列出十一部位。0 至 5 和 13 为左侧，右侧细分为 6 至 11，外壁为 6 和 11。
""")
    for path in (
        demo / "fit/calibration.npz",
        root / "individual.npz",
        Path("study/results.json"),
    ):
        (results / path.name).write_bytes(path.read_bytes())
    digests = {}
    for folder in (inputs, results):
        for path in folder.iterdir():
            path.chmod(0o400)
            digests[str(path.relative_to(demo))] = sha(path)
    return digests


def interrupt_extract(data: Path, runs: Path) -> None:
    """仅在演练子进程中，读完第一份心电图就强制结束。"""
    from percuss.cli import app
    from percuss.study import records

    def stop(stream: TextIO) -> tuple[np.ndarray, bool, bool]:
        result = beats(stream)
        os.kill(os.getpid(), signal.SIGKILL)
        return result

    records.beats = stop
    app(
        args=[
            "study",
            "--rehearsal",
            "--extract",
            "--data",
            str(data),
            "--runs",
            str(runs),
            "--retry-note",
            "已核实缺数值并提交处理，验证取心跳中断",
        ]
    )


def rehearse(data: Path, runs: Path) -> None:
    """真实调用三步命令，让诊断表在第一步期间不存在，逐次检查拒绝原因。"""
    demo = runs / "rehearsal"
    if Path.cwd() != demo / "clone":
        raise ValueError("演练须在 runs/rehearsal/clone 的干净本地副本内运行")
    fixtures(data, demo)
    results = {}

    def invoke(name: str, flag: str, expected: str, *extra: str) -> None:
        """同时核对退出状态和提示，避免把其他命令错误当成保护生效。"""
        cmd = [
            str(Path(sys.executable).parent / "percuss"),
            "study",
            "--rehearsal",
            "--data",
            str(data),
            "--runs",
            str(runs),
            "--" + flag,
            *extra,
        ]
        r = subprocess.run(
            cmd,
            capture_output=True,
            check=False,
            text=True,
            env={**os.environ, "PYTHONPATH": str(Path.cwd() / "src")},
        )
        message = (r.stdout + r.stderr).strip()
        print(name, r.returncode, message, flush=True)
        if bool(r.returncode) != bool(expected) or expected not in message:
            raise RuntimeError(f"演练步骤异常 {name}")
        results[name] = {"code": r.returncode, "message": message}

    retry = "--retry-note"
    record_file = Path("src/percuss/study/records.py")

    def fix(old: str, new: str, description: str) -> None:
        """仅在独立演练仓库中提交针对假资料的改动，不触碰原工作区。"""
        top = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], text=True
        ).strip()
        if Path(top) != demo / "clone" or not Path(".git").is_dir():
            raise ValueError("只能在演练仓库中提交")
        source = record_file.read_text()
        if source.count(old) != 1:
            raise ValueError("待演练的处理分支已变化")
        record_file.write_text(source.replace(old, new))
        subprocess.run(
            [
                "git",
                "commit",
                "-qm",
                "test(study): " + description,
                "--",
                str(record_file),
            ],
            check=True,
        )

    def tamper(path: Path, step: str, name: str, *extra: str) -> None:
        """仅在演练中短暂修改副本，最后原样恢复。"""
        old = path.read_bytes()
        path.chmod(0o600)
        try:
            path.write_bytes(old + b"changed")
            path.chmod(0o400)
            invoke(name, step, "校验失败", *extra)
        finally:
            path.chmod(0o600)
            path.write_bytes(old)
            path.chmod(0o400)

    dirty = Path("study/rehearsal-dirty.txt")
    dirty.touch(exist_ok=False)
    try:
        invoke("dirty", "freeze", "工作区不干净")
    finally:
        dirty.unlink()
    invoke("freeze", "freeze", "")
    history = demo / "locked/study"
    table = demo / "locked" / DIAGNOSIS
    hidden = demo / "held.xlsx"
    table.rename(hidden)
    try:
        invoke("early_score", "score", "必须先成功")
        calibration = demo / "fit/calibration.npz"
        tamper(calibration, "extract", "changed_file")
        invoke("bad_record", "extract", "记录缺数值 1 处")
        invoke("missing_note", "extract", retry)
        note = "核实一份记录缺数值，按缺早搏处理"
        fix(
            'raise RecordError("记录缺数值")',
            "return np.zeros((16, 40), dtype=np.float32), False, False",
            note,
        )
        invoke("stale", "extract", "校验失败", retry, note)
        invoke("refreeze_note", "refreeze", retry)
        tamper(calibration, "refreeze", "changed_calibration", retry, note)
        tamper(demo / "fit/train.npz", "refreeze", "changed_fit", retry, note)
        invoke("refreeze_record", "refreeze", "", retry, note)
        killed = subprocess.run(
            [
                sys.executable,
                __file__,
                "--interrupt-extract",
                "--data",
                str(data),
                "--runs",
                str(runs),
            ],
            env={**os.environ, "PYTHONPATH": str(Path.cwd() / "src")},
            check=False,
        )
        interrupted = history / "extract-002"
        if (
            killed.returncode != -signal.SIGKILL
            or not (interrupted / "started.json").exists()
            or (interrupted / "failed.json").exists()
        ):
            raise RuntimeError("没有在提取过程中强制结束")
        results["interrupted"] = {
            "code": killed.returncode,
            "message": "提取第一份心电图后被强制结束",
        }
        invoke("interrupted_note", "extract", retry)
        invoke("extract", "extract", "", retry, "取心跳中断，保留原尝试并重新提取")
        invoke("repeat_extract", "extract", "不能重复")
        note = "把缺数值处理限于恰好缺一个值的记录，重取核对"
        fix("if np.isnan(signal).any():", "if np.isnan(signal).sum() == 1:", note)
        invoke("refreeze_limit", "refreeze", "", retry, note)
        invoke("reextract_note", "reextract", retry)
        invoke("reextract", "reextract", "", retry, note)
        if (history / "labels.npz").exists() or Path("study/results.json").exists():
            raise RuntimeError("取心跳时产生了标签或成绩")
    finally:
        hidden.rename(table)
    waves = demo / "locked" / WAVES
    hidden = demo / "held.zip"
    waves.rename(hidden)
    try:
        tamper(history / "beats.npz", "score", "changed_beats")
        invoke("bad_site", "score", "部位未知 1 处", retry, "已恢复心跳文件")
        invoke("missing_score_note", "score", retry)
        note = "核实一个名称在十一部位以外，保留左右，部位置空"
        fix("SITES.update({", 'SITES.update({"演练范围外": -1, ', note)
        invoke("refreeze_site", "refreeze", "", retry, note)
        invoke("score", "score", "", retry, note)
    finally:
        hidden.rename(waves)
    summary = Path("study/results.json")
    summary.rename(demo / "saved.json")
    try:
        for step in ("score", "refreeze", "reextract", "extract"):
            invoke(
                "after_" + step, step, "禁止再次打开", retry, "演练验证评分后不允许重开"
            )
    finally:
        (demo / "saved.json").rename(summary)
    seal(
        demo / "evidence.json",
        {
            "steps": results,
            "sha256": export(demo),
            "frozen": sha(Path("study/frozen.json")),
        },
    )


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument(
        "--interrupt-extract", action="store_true", help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.interrupt_extract:
        interrupt_extract(args.data.resolve(), args.runs.resolve())
    else:
        rehearse(args.data.resolve(), args.runs.resolve())
