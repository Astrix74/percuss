"""只在演练副本运行假考试。检查命令仅复核演练留档，不调用正式打开入口。"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from report import Check, report

from percuss.anatomy.sites import DETAILED, PATCH_SITE
from percuss.audit.mismatch import TRAINING
from percuss.data.pilot import pilot_ids
from percuss.study.exam import load, read_only, seal, sha
from percuss.study.records import DIAGNOSIS, WAVES, pilot_table


def fixtures(data: Path, demo: Path) -> None:
    """用 84 人的 CSV 和诊断表制成原始格式。只创建新文件。"""
    root = demo / "locked"
    root.mkdir(mode=0o700)
    table = pilot_table(data)
    with ZipFile(root / WAVES, "x", ZIP_DEFLATED, compresslevel=1) as archive:
        for row in table:
            key = row["HospitalID"]
            archive.write(data / "otva/pilot" / f"{key}.csv", f"records/{key}.csv")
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

        def tamper(path: Path, step: str, name: str, expected: str) -> None:
            """仅在演练中短暂修改副本，最后原样恢复。"""
            old = path.read_bytes()
            path.chmod(0o600)
            try:
                path.write_bytes(old + b"changed")
                path.chmod(0o400)
                invoke(name, step, expected)
            finally:
                path.chmod(0o600)
                path.write_bytes(old)
                path.chmod(0o400)

        tamper(demo / "fit/calibration.npz", "extract", "changed_file", "校验失败")
        invoke("extract", "extract", "")
        invoke("repeat_extract", "extract", "不能重复")
        if (history / "labels.npz").exists() or Path("study/results.json").exists():
            raise RuntimeError("取心跳时产生了标签或成绩")
    finally:
        hidden.rename(table)
    tamper(history / "beats.npz", "score", "changed_beats", "校验失败")
    invoke("missing_note", "score", "--retry-note")
    invoke(
        "score",
        "score",
        "",
        "--retry-note",
        "演练已恢复取心跳时的原始文件，并核对校验值",
    )
    summary = Path("study/results.json")
    summary.rename(demo / "saved.json")
    try:
        invoke("repeat_score", "score", "禁止再次打开")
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


def check(runs: Path) -> bool:
    """仅检查演练目录的标记、哈希、试验组拆分和汇总，不接收锁定组路径。"""
    demo = runs / "rehearsal"
    history = demo / "locked/study"
    checks = []
    try:
        evidence = json.loads((demo / "evidence.json").read_text())
        actions = evidence["steps"]
        ok = all(actions[k]["code"] == 0 for k in ("freeze", "extract", "score"))
        refused = all(
            actions[k]["code"] != 0
            for k in (
                "dirty",
                "early_score",
                "repeat_extract",
                "changed_file",
                "changed_beats",
                "missing_note",
                "repeat_score",
            )
        )
        checks.extend(
            [
                Check("演练冻结、取心跳和评分", int(ok), "=", 1),
                Check("拒绝脏工作区、越序、重开和文件改动", int(refused), "=", 1),
            ]
        )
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
        dates = [
            json.loads((history / key).read_text())["time"]
            for key in (
                "extract-001/started.json",
                "extracted.json",
                "score-001/started.json",
                "score-001/failed.json",
                "score-002/started.json",
                "scoring.json",
                "completed.json",
            )
        ]
        checks.append(
            Check("标记时间顺序和只读文件校验", int(dates == sorted(dates)), "=", 1)
        )
        z = load(demo / "inputs/patients.npz")
        if list(z["ids"]) != sorted(pilot_ids(), key=int) or not all(
            z[k].shape == (84, 5, 48) for k in ("seeds", *TRAINING)
        ):
            raise ValueError("演练输入不完整")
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
    except (ValueError, KeyError, OSError) as e:
        print("演练证据缺失或校验失败", e)
        checks.append(Check("演练记录完整", 0, "=", 1))
    return report("study", runs, checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    rehearse(args.data.resolve(), args.runs.resolve())
