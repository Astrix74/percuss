"""先在三档误差中选一档，再训练五个正式模型和五个独立的模拟考试模型。"""

import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np

from percuss.anatomy.patient import HeartFrame, alignment
from percuss.anatomy.sites import patches, training_centers
from percuss.data.pilot import Pilot, read_pilot
from percuss.infer.calibrate import evaluate, fit
from percuss.infer.library import Library, current_library, load_library, split_cases
from percuss.infer.locate import representatives, similarity
from percuss.physics import simulation
from percuss.run import save, write_json


def training_directory(root: Path, size: int, use_sinus: bool) -> Path:
    """两种主模型各自保存选档、权重和考试结果，共用同一份物理波形。"""
    mode = "paired" if use_sinus else "pvc"
    return root / f"train-{size}-{mode}"


def pilot_inputs(pilot: Pilot, use_sinus: bool) -> np.ndarray:
    """缺失的正常心跳已经在读取时补零，只看早搏时清空整个后八路。"""
    return np.concatenate(
        (pilot.ectopic, pilot.sinus if use_sinus else np.zeros_like(pilot.sinus)),
        axis=1,
    )


def training_labels(
    runs: Path, library: Library, train: np.ndarray, path: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用同一套旋转对齐训练节点和所有起点，考试心脏只参与分块指派。"""
    if not path.exists():
        mean = HeartFrame.read(runs, "average")
        rotations = {}
        position = np.empty_like(library.position)
        for name in np.unique(library.heart):
            rotation = alignment(HeartFrame.read(runs, name), mean)
            rotations[name] = rotation
            # 案例库已减去主动脉瓣中心。转动相对向量等价于转正两点再相减。
            rows = library.heart == name
            position[rows] = library.position[rows] @ rotation.T
        centers = training_centers(runs, library.heart[train], rotations)
        label = patches(position, library.site, centers)
        save(path, centers=centers, labels=label, train=train, position=position)
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive["train"], train):
            raise ValueError("分块缓存的训练人群与本次不同")
        return archive["centers"], archive["labels"], archive["position"]


def fit_seed(
    root: Path,
    output: Path,
    strength: int,
    seed: int,
    use_sinus: bool,
    real: np.ndarray,
) -> np.ndarray:
    """只用模拟数据训练一个种子，完成后再对未参与反向传播的试验波形前向预测。"""
    from percuss.infer.network import probabilities, train

    library = load_library(root)
    with np.load(output / "atlas.npz", allow_pickle=False) as atlas:
        labels = atlas["labels"].ravel()
    path = output / "seeds" / f"level-{strength}-seed-{seed}.safetensors"
    model = train(library.inputs(use_sinus), labels, seed, strength, use_sinus, path)
    return probabilities(model, real)


def exam_inputs(beats: np.ndarray, fold: int, use_sinus: bool) -> np.ndarray:
    """让本轮考试和两版互考共用同一份逐折噪声，禁用正常心跳时将后八路清零。"""
    rows = beats.reshape(-1, 16, 40)
    noise = np.random.default_rng([1, fold]).normal(0, 0.12, rows.shape)
    inputs = rows + noise.astype(np.float32)
    if not use_sinus:
        inputs[:, 8:] = 0
    return inputs


def fit_fold(
    root: Path, output: Path, strength: int, fold: int, use_sinus: bool
) -> str:
    """同时留出一组心脏和一组躯干，按病人分组后才展开四十次早搏。"""
    from percuss.infer.network import probabilities, train

    directory = output / f"fold-{fold}"
    result = directory / "exam.npz"
    if result.exists():
        with np.load(result, allow_pickle=False) as archive:
            if (
                str(archive["physics_version"]) != simulation.PHYSICS_VERSION
                or bool(archive["use_sinus"]) != use_sinus
                or int(archive["strength"]) != strength
            ):
                raise ValueError("考试缓存的物理版本、输入或误差档不符")
        return directory.name
    library = load_library(root)
    training, exam = split_cases(library.heart, library.torso, fold)
    centers, labels, position = training_labels(
        root.parent, library, training, directory / "atlas.npz"
    )
    x = library.inputs(use_sinus).reshape(-1, 40, 16, 40)
    model = train(
        x[training].reshape(-1, 16, 40),
        labels[training].ravel(),
        100 + fold,
        strength,
        use_sinus,
        directory / f"fold-{fold}.safetensors",
    )
    rows = exam_inputs(x[exam], fold, use_sinus)
    probability = probabilities(model, rows)
    save(
        result,
        probability=probability,
        centers=centers,
        position=position[exam].reshape(-1, 3),
        labels=labels[exam].ravel(),
        exam=exam,
        heart=library.heart[exam],
        torso=library.torso[exam],
        training=training,
        strength=np.asarray(strength),
        physics_version=np.asarray(simulation.PHYSICS_VERSION),
        use_sinus=np.asarray(use_sinus),
    )
    return directory.name


def export_models(
    root: Path,
    output: Path,
    strength: int,
    pilot: Pilot,
    mean: np.ndarray,
    use_sinus: bool,
) -> None:
    """导出五个网络、试验组汇总校准参数以及每块的模拟代表波形。"""
    directory = output / "ensemble"
    directory.mkdir(exist_ok=True)
    for seed in range(5):
        temp = directory / f"model-{seed}.part"
        shutil.copyfile(
            output / "seeds" / f"level-{strength}-seed-{seed}.safetensors", temp
        )
        temp.replace(directory / f"model-{seed}.safetensors")
    library = load_library(root)
    with np.load(output / "atlas.npz", allow_pickle=False) as atlas:
        bank = representatives(
            library.ectopic.reshape(-1, 8, 40), atlas["labels"].ravel()
        )
        centers = atlas["centers"]
    threshold = np.quantile(1 - similarity(pilot.ectopic, bank).max(axis=(1, 2)), 0.95)
    calibration = fit(mean, pilot.left, pilot.site)
    save(
        directory / "calibration.npz",
        intercept=np.asarray(calibration.intercept),
        slope=np.asarray(calibration.slope),
        temperature=np.asarray(calibration.temperature),
        weights=calibration.weights,
        threshold=np.asarray(threshold),
        examples=bank,
        use_sinus=np.asarray(use_sinus),
        strength=np.asarray(strength),
        physics_version=np.asarray(simulation.PHYSICS_VERSION),
        centers=centers,
        source=np.asarray("Figshare 4668086.v2 pilot"),
        patients=np.asarray(len(pilot.ids)),
    )


def run_training(
    data: Path, runs: Path, jobs: int, timing: dict[str, float], single: bool = False
) -> Path:
    """把每次训练放入独立目录，已完成的模型和轮次都能在中断后复用。"""
    if not 1 <= jobs <= 5:
        raise ValueError("计算进程数量应为 1 至 5")
    for key in (
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[key] = "1"
    root, manifest = current_library(runs, single)
    size = manifest["patients"]
    use_sinus = manifest["use_sinus"]
    if not single and size < 3000:
        raise ValueError("正式训练至少需要三千个虚拟病人，小规模验证请用 --single")
    output = training_directory(root, size, use_sinus)
    start = perf_counter()
    library = load_library(root)
    training_labels(runs, library, np.arange(size), output / "atlas.npz")
    del library
    pilot = read_pilot(data, runs)
    real = pilot_inputs(pilot, use_sinus)
    timing["atlas"] = perf_counter() - start
    start = perf_counter()
    if single:
        p = fit_seed(root, output, 1, 0, use_sinus, real)
        metrics = evaluate(p, pilot).metrics
        write_json(output / "smoke.json", metrics)
        print("单心脏验证完成，共", len(p), "份试验预测，不计入正式成绩。", flush=True)
        return output
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        path = output / "selection.json"
        predictions = []
        if path.exists():
            selection = json.loads(path.read_text())
            if (
                selection["physics_version"] != simulation.PHYSICS_VERSION
                or selection["use_sinus"] != use_sinus
                or selection["selected_on"] != size
            ):
                raise ValueError("选档记录与物理版本、输入或人数不符")
            best = int(selection["strength"])
            print(f"续训使用本次选定的 {best} 倍模拟器误差。", flush=True)
        else:
            # 三档共用相同的起始种子和训练集，选择标准只看试验组留一左右损失。
            trials = {
                k: pool.submit(fit_seed, root, output, k, 0, use_sinus, real)
                for k in (0, 1, 2)
            }
            initial = [trials[k].result() for k in (0, 1, 2)]
            losses = [evaluate(p, pilot).metrics["side_loss"] for p in initial]
            best = int(np.argmin(losses))
            print(
                f"试验组留一左右对数损失 {losses}，选定 {best} 倍模拟器误差。",
                flush=True,
            )
            predictions.append(initial[best])
            selection = {
                "levels": [0, 1, 2],
                "losses": losses,
                "strength": best,
                "use_sinus": use_sinus,
                "selected_on": size,
                "physics_version": simulation.PHYSICS_VERSION,
            }
            write_json(path, selection)
        timing["selection"] = perf_counter() - start
        start = perf_counter()
        seeds = [
            pool.submit(fit_seed, root, output, best, s, use_sinus, real)
            for s in range(len(predictions), 5)
        ]
        folds = [
            pool.submit(fit_fold, root, output, best, fold, use_sinus)
            for fold in range(5)
        ]
        controls = []
        control_mean = None
        control = output / "pvc-only"
        if use_sinus:
            # 两个模型使用相同起点、分块、种子和误差档；对照不再单独选档或考试。
            control.mkdir(exist_ok=True)
            temp = control / "atlas.part"
            shutil.copyfile(output / "atlas.npz", temp)
            temp.replace(control / "atlas.npz")
            pvc = pilot_inputs(pilot, False)
            controls = [
                pool.submit(fit_seed, root, control, best, seed, False, pvc)
                for seed in range(5)
            ]
        predictions.extend(f.result() for f in seeds)
        mean = np.mean(predictions, axis=0)
        timing["ensemble"] = perf_counter() - start
        for task in as_completed(folds):
            print(f"{task.result()} 模拟考试完成", flush=True)
        if controls:
            control_mean = np.mean([task.result() for task in controls], axis=0)
            print("只看早搏的五个对照模型训练完成。", flush=True)
        timing["combined_training"] = perf_counter() - start
    start = perf_counter()
    export_models(root, output, best, pilot, mean, use_sinus)
    if control_mean is not None:
        export_models(root, control, best, pilot, control_mean, False)
    timing["export"] = perf_counter() - start
    print(f"五个种子的平均模型和校准数据已保存到 {output / 'ensemble'}", flush=True)
    return output
