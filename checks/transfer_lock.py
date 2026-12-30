"""冻结每批研究的计划、代码、输入指纹和环境，在运行前再次核对。"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path("runs/sim-to-real")
LIB = Path("runs/library-layerspeed-v4")
RAW = Path("runs/open-check/source/otva")
THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def save(path: Path, value: object) -> None:
    """独占写入完整 JSON，禁止覆盖原记录或保存非法数值。"""
    content = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(content + "\n")


def digest(path: Path) -> str:
    """逐块读取原始字节，不解析数据。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digests(paths: list[Path]) -> dict[str, str]:
    """按文件名排序以便复查。"""
    return {str(path): digest(path) for path in sorted(set(paths))}


def check_files(locked: dict[str, str]) -> None:
    """有文件缺失或摘要变化即停止。"""
    for name, want in locked.items():
        if digest(Path(name)) != want:
            raise ValueError(f"冻结后内容变化，停止执行 {name}")


def environment() -> dict:
    """仅记录计算所需的版本和环境设置，排除用户名、本机路径和机密。"""
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "release": platform.release(),
        "arch": platform.machine(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "numpy",
                "scipy",
                "torch",
                "safetensors",
                "scikit-learn",
                "pytest",
                "matplotlib",
            )
        },
        "threads": {key: os.environ.get(key) for key in THREADS},
    }


def data_paths(groups: list[str]) -> list[Path]:
    """显式列出允许的输入组，不扫描其他运行目录。"""
    paths = []
    for group in groups:
        if group == "otva":
            paths.extend(
                [
                    RAW / "PVCVTRawECGData.zip",
                    RAW / "Diagnosis.xlsx",
                    Path("study/pilot_patients.json"),
                ]
            )
        elif group == "simulation":
            paths.extend(
                [
                    LIB / "manifest.json",
                    LIB / "settings.json",
                    Path("runs/check/physics.json"),
                ]
            )
            paths.extend(
                LIB / f"blocks/{i:05}-{i + 49:05}.npz" for i in range(0, 4500, 50)
            )
            paths.extend(
                LIB / f"train-4500-paired/fold-{i}/{name}.npz"
                for i in range(5)
                for name in ("exam", "atlas")
            )
        else:
            raise ValueError("未定义的数据来源")
    return paths


def utc() -> str:
    """用 UTC 标明真实本地记录时间。"""
    return datetime.now(UTC).isoformat(timespec="seconds")


def freeze(folder: Path) -> None:
    """先验证规则锁及测试，再保存含未提交源码的复现快照。"""
    config = json.loads((folder / "config.json").read_text())
    if (folder / "manifest.json").exists():
        raise FileExistsError("已有冻结版本")
    rules = {
        line.split(maxsplit=1)[1]: line.split()[0]
        for line in (folder / "rules.sha256").read_text().splitlines()
    }
    if set(rules) != set(config["protocol"] + ["config.json"]):
        raise ValueError("规则摘要与方案文件不一致")
    check_files({str(folder / k): v for k, v in rules.items()})
    files = [Path(x) for x in config["sources"] + config["tests"]]
    files += list(Path("src/percuss").rglob("*.py"))
    files += [
        Path(p)
        for p in (
            "src/percuss/sources.toml",
            "pyproject.toml",
            "uv.lock",
            "checks/__init__.py",
            "checks/transfer_lock.py",
        )
    ]
    files.extend(folder / name for name in [*rules, "rules.sha256"])
    inputs = data_paths(config["data"]) + [Path(p) for p in config["files"]]
    env = environment()
    if any(v != "1" for v in env["threads"].values()):
        raise ValueError("本研究要求单线程计算")
    code = digests(files)
    test_cmd = [sys.executable, "-m", "pytest", "-q", *config["tests"]]
    with (folder / "acceptance.log").open("x") as log:
        subprocess.run(test_cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    check_files(code)
    archive = folder / "snapshot.tar.gz"
    with tarfile.open(archive, "x:gz") as package:
        for name in code:
            package.add(name, recursive=False)
    save(
        folder / "manifest.json",
        {
            "locked_utc": utc(),
            "type": "local prospective lock; previously seen cohort",
            "code": code,
            "inputs": digests(inputs),
            "environment": env,
            "checks": ["python", *test_cmd[1:]],
            "evidence": digests([archive, folder / "acceptance.log"]),
            "configuration": config,
        },
    )
    print("Locked", folder.name, digest(folder / "manifest.json"))


def verify(folder: Path) -> dict:
    """先检查所有绑定的内容和计算环境，不读取尚未锁定的参测输入。"""
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["environment"] != environment():
        raise ValueError("环境不同，停止执行")
    for name in ("code", "evidence", "inputs"):
        check_files(manifest[name])
    return manifest["configuration"]


def execute(folder: Path) -> None:
    """独占一轮运行，保存每步耗时和退出状态。中断不自动覆盖。"""
    config = verify(folder)
    start = time.monotonic()
    steps = []
    deadline = start + config["timeout"]
    save(
        folder / "started.json",
        {
            "start_utc": utc(),
            "pid": os.getpid(),
            "manifest": digest(folder / "manifest.json"),
        },
    )
    private = ROOT / "private" / folder.name
    private.mkdir(mode=0o700, parents=True)
    with (folder / "run.log").open("x") as log:
        try:
            for command in config["commands"]:
                check_files(json.loads((folder / "manifest.json").read_text())["code"])
                cmd = ["-m", *command, str(folder), str(private)]
                now = time.monotonic()
                step = {"argv": ["python", *cmd], "start_utc": utc(), "exit": None}
                steps.append(step)
                print(step, file=log, flush=True)
                result = subprocess.run(
                    [sys.executable, *cmd],
                    check=False,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=deadline - now,
                )
                step.update(
                    seconds=round(time.monotonic() - now, 3), exit=result.returncode
                )
                print(step, file=log, flush=True)
                result.check_returncode()
            verify(folder)
            outputs = [p for p in private.rglob("*") if p.is_file()]
            outputs += [
                p
                for p in folder.glob("*")
                if p.is_file() and p.name not in ("run.log", "outputs.json")
            ]
            save(folder / "outputs.json", digests(outputs))
        finally:
            save(
                folder / "exit.json",
                {
                    "steps": steps,
                    "end_utc": utc(),
                    "seconds": round(time.monotonic() - start, 3),
                    "complete": (folder / "outputs.json").is_file(),
                },
            )
    print("Completed", folder.name)


def main() -> None:
    """从仓库根目录按编号锁定、核验或执行研究。"""
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "verify", "run"))
    parser.add_argument("round")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]{2}-[a-z0-9-]+", args.round):
        raise ValueError("研究轮次名称不正确")
    folder = ROOT / "rounds" / args.round
    {"freeze": freeze, "verify": verify, "run": execute}[args.action](folder)


if __name__ == "__main__":
    main()
