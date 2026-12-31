"""核对源码包和 wheel，在隔离目录用已安装的命令生成离线成果。

运行 uv run python -m checks distribution 在终端查看核对结果。
"""

import json
import os
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def check_archives(dist: Path) -> None:
    """按清单逐字节验证运行资源，禁止把开发机目录或原始记录带入压缩包。"""
    (wheel,) = dist.glob("*.whl")
    if wheel.stat().st_size > 40_000_000:
        raise ValueError("含两套模型的安装包超过 40 MB")
    (source,) = dist.glob("*.tar.gz")
    with tarfile.open(source) as archive:
        paths = set()
        for member in archive:
            path = PurePosixPath(member.name)
            if member.isdir():
                continue
            rel = path.relative_to(path.parts[0])
            if not member.isfile() or rel.is_absolute() or ".." in rel.parts:
                raise ValueError("源码包应只含正常的文件")
            if rel.parts[0] in {
                "runs",
                "data",
                ".git",
                ".claude",
                ".openidea",
                ".venv",
            } or {"node_modules", "__pycache__"} & set(rel.parts):
                raise ValueError("源码包混入开发或运行目录")
            if (
                rel.suffix.lower()
                in {".zip", ".xlsx", ".csv", ".jsonl", ".pt", ".pkl", ".npy"}
                and str(rel) != "src/percuss/viewer/simulated-outflow.csv"
            ):
                raise ValueError("源码包混入非发布数据")
            paths.add(str(rel))
    required = {
        "CITATION.cff",
        "README.md",
        "README.en.md",
        "THIRD_PARTY.md",
        "uv.lock",
        "pyproject.toml",
        "study/results.json",
        "docs/research/first-stage.md",
        "docs/research/comparisons.md",
        "docs/research/comparisons.json",
        "docs/research/comparison-plan.md",
        "docs/research/svm-plan.md",
        "docs/research/origin-network-plan.md",
        "docs/research/origin-network.md",
        "docs/research/origin-network.json",
        "checks/__main__.py",
        "checks/origin/__init__.py",
        "checks/clinical/__init__.py",
        "checks/bench/__init__.py",
        "checks/patients/__init__.py",
        "checks/pages/__init__.py",
        "checks/simulation/__init__.py",
        "src/percuss/learn/linear.py",
        "src/percuss/learn/features.py",
        "src/percuss/metrics/pairs.py",
        "checks/origin/run.py",
        "checks/origin/final.py",
        "checks/origin/founder.py",
        "checks/origin/models.py",
        "checks/origin/scores.py",
        "checks/origin/selection.py",
        "checks/origin/transfer.py",
        "tests/test_origin.py",
        "tests/test_origin_founder.py",
        "tests/test_origin_package.py",
        "tests/test_origin_selection.py",
        "tests/test_viewer_realdata.py",
        "src/percuss/infer/structure.py",
        "src/percuss/infer/waves.py",
        "src/percuss/infer/ensemble.py",
        "src/percuss/infer/origin.py",
        "src/percuss/infer/origin-v5/model.json",
        "src/percuss/infer/origin-v5/per-beat/settings.json",
        "src/percuss/infer/origin-v5/per-beat/weights.safetensors",
        "src/percuss/infer/origin-v5/transfer/settings.json",
        "src/percuss/infer/origin-v5/transfer/weights.safetensors",
        "src/percuss/viewer/origin-pairs.json",
        "docs/release.md",
        "viewer/explore.bin",
        "checks/clinical/literature.py",
        "tests/test_papers.py",
        "checks/origin/split_unit.py",
        "docs/research/split-unit.json",
        "docs/research/split-unit.md",
        "tests/test_split_unit.py",
        "checks/pages/paper.py",
        "checks/pages/paper_figures.py",
        "checks/pages/paper_labels.py",
        "checks/pages/style.py",
        "tests/test_paper.py",
        "paper/paper.zh.tex",
        "paper/paper.en.tex",
        "paper/preamble.tex",
        "paper/numbers.tex",
        "paper/references.bib",
        "paper/README.md",
        "paper/tripod-ai.md",
        *{
            f"paper/figures/{lang}/{name}.pdf"
            for lang in ("zh", "en")
            for name in ("design", "coverage", "differences", "pairs", "gap")
        },
        "docs/specs/benchmark.md",
        "docs/guides/benchmark.md",
        "docs/research/bench-v1.json",
        "docs/research/bench-v2.json",
        "docs/research/bench-v2-simulation.json",
        "docs/research/bench-v2.md",
        "docs/research/external-sites.md",
        "docs/research/external-sites.json",
        "docs/research/external-sites-plan.md",
        "checks/bench/external_sites.py",
        "checks/bench/site_models.py",
        "tests/test_external_sites.py",
        "checks/bench/demo.py",
        "checks/bench/history.py",
        "checks/bench/v2.py",
        "src/percuss/bench/demo.npz",
        "examples/bench_predict.py",
        "tests/test_benchmark.py",
    }
    if not required <= paths:
        raise ValueError(f"源码包缺少 {sorted(required - paths)}")

    with ZipFile(wheel) as package:
        files = {n for n in package.namelist() if ".dist-info/" not in n}
        expected = {
            p.relative_to(ROOT / "src").as_posix(): p
            for p in (ROOT / "src/percuss").rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"
        }
        expected["percuss/data/pilot_patients.json"] = (
            ROOT / "study/pilot_patients.json"
        )
        if files != set(expected):
            raise ValueError("安装包与源码清单不同")
        for name, path in expected.items():
            if (
                package.read(name) != path.read_bytes()
                or path.relative_to(ROOT).as_posix() not in paths
            ):
                raise ValueError(f"源码或安装资源不一致 {name}")
        for name in ("LICENSE", "THIRD_PARTY.md"):
            if not any(
                n.endswith(".dist-info/licenses/" + name) for n in package.namelist()
            ):
                raise ValueError("安装包缺少许可声明")


def smoke(python: Path) -> None:
    """用指定的非开发环境执行安装包，跳过当前目录及用户路径。"""
    with TemporaryDirectory() as tmp:
        work = Path(tmp)

        python = python.absolute()
        subprocess.run(
            [
                str(python),
                "-I",
                "-c",
                "from pathlib import Path; import percuss,sys; p=Path(percuss.__file__).resolve(); assert p.is_relative_to(Path(sys.prefix).resolve()); Path('sample.csv').write_bytes((p.parent/'viewer/simulated-outflow.csv').read_bytes())",
            ],
            cwd=work,
            check=True,
        )
        executable = python.with_name("percuss.exe" if os.name == "nt" else "percuss")
        env = {
            k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}
        }
        for command in [
            ["locate", "sample.csv", "--fs", "2000"],
            ["explore"],
            ["quiz", "make", "--out", "quiz"],
            ["bench", "export", "--task", "side", "--out", "exam"],
            [
                "bench",
                "baseline",
                "--name",
                "yoshida",
                "--inputs",
                "exam/inputs.jsonl",
                "--out",
                "control.jsonl",
            ],
        ]:
            subprocess.run([str(executable), *command], cwd=work, env=env, check=True)
        subprocess.run(
            [
                str(python),
                "-I",
                "-S",
                str(ROOT / "examples/bench_predict.py"),
                "exam/inputs.jsonl",
                "external.jsonl",
            ],
            cwd=work,
            env=env,
            check=True,
        )
        subprocess.run(
            [
                str(executable),
                "bench",
                "evaluate",
                "--key",
                "exam/private/key.json",
                "--predictions",
                "external.jsonl",
                "--against",
                "control.jsonl",
                "--json",
                "score.json",
            ],
            cwd=work,
            env=env,
            check=True,
        )
        score = json.loads((work / "score.json").read_text())
        if score["metrics"]["total"] != 48 or not score["difference"]["valid"]:
            raise ValueError("独立答卷核对失败")
        data = json.loads((work / "report.json").read_text())
        if (
            data["version"] != 2
            or data["model"]["name"] != "origin-v5"
            or not data["record"]["simulated"]
            or {"patches", "outside", "conditional"}.intersection(data)
            or len(data["sites"]) != 11
            or len({s["name"] for s in data["sites"]}) != 11
            or any("conditional" in s for s in data["sites"])
            or abs(sum(s["probability"] for s in data["sites"]) - 1) > 1e-6
        ):
            raise ValueError("模拟报告不完整")
        if not all(
            (work / name).stat().st_size
            for name in ["report.html", "explore.html", "quiz/key.json"]
        ):
            raise ValueError("离线成果缺失")
        if len((work / "quiz/questions.jsonl").read_text().splitlines()) != 11:
            raise ValueError("模拟题数量不符")
