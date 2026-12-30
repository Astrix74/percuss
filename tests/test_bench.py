"""用合成波形检查模型接口、分折、配对比较和断点。"""

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from percuss.audit.worlds import ANGLES, WORLDS, audit_root
from percuss.bench import exam, runner, scoring, validate
from percuss.bench.models import Neighbors, Transformer, resnet
from percuss.cli import app
from percuss.data.pilot import Pilot
from percuss.infer.folds import Fold, exam_inputs, split_cases
from percuss.infer.network import network
from percuss.metrics.classification import side
from percuss.run import save
from percuss.simulate.library import Library, assignments


@pytest.mark.parametrize(
    "p, message",
    [
        (np.ones((2, 47)), "形状"),
        (np.ones((1, 48)), "形状"),
        (np.full((2, 48), np.inf), "有限"),
        (np.full((2, 48), np.nan), "有限"),
        (np.tile([2.0, -1.0] + [0.0] * 46, (2, 1)), "负"),
        (np.zeros((2, 48)), "和"),
    ],
)
def test_reject(p: np.ndarray, message: str) -> None:
    """外接模型返回的概率不合法时，考场应指出原因。"""
    with pytest.raises(ValueError, match=message):
        validate(p, 2)


def test_split(tmp_path: Path) -> None:
    """选参时留出整组解剖，并排除所有折的考试病人。"""
    cases = assignments(4500)
    heart = np.array([c.heart for c in cases])
    torso = np.array([c.torso for c in cases])
    parts = [
        Fold(i, tmp_path, *split_cases(heart, torso, i), np.zeros((48, 3)))
        for i in range(5)
    ]
    train, valid = exam.inner_split(parts)
    people = np.concatenate([train, valid])
    assert len(train) == 1668 and len(valid) == 40
    assert np.isin(people, parts[0].training).all()
    assert not np.isin(people, np.concatenate([p.exam for p in parts])).any()
    for anatomy in (heart, torso):
        assert set(anatomy[train]).isdisjoint(anatomy[valid])
        assert set(anatomy[valid]) == set(anatomy[parts[1].exam])


def test_networks() -> None:
    """检查两个对照网络的参数量和分块输出形状。"""

    def params(model: torch.nn.Module) -> int:
        """计算参数总数，与基准网络作比较。"""
        return sum(p.numel() for p in model.parameters())

    cnn = params(network())
    large, small = resnet(), Transformer()
    assert 8 * cnn <= params(large) <= 12 * cnn
    assert 0.5 * cnn <= params(small) <= 2 * cnn
    for model in (large, small):
        x = torch.randn(3, 16, 40)
        assert model(x).shape == (3, 48)


def test_neighbors() -> None:
    """第 65 拍的早搏完全相反，即使正常心跳相同也应被排除。"""
    beat = np.arange(640, dtype=np.float32).reshape(1, 16, 40)
    x = np.repeat(beat, 65, axis=0)
    x[:64, 8:] *= -1
    x[-1, :8] *= -1
    locator = Neighbors()
    locator.fit(x, np.arange(65) // 32, 0)
    actual = validate(locator.predict(beat), 1)
    expected = (np.array([32, 32] + [0] * 46) + 1 / 48) / 65
    np.testing.assert_allclose(actual[0], expected)


def test_paired_rule() -> None:
    """两模型各自波动很大，但同轮重抽的下降差恒定。"""
    drop = np.linspace(0, 0.3, 2001)
    size = np.ones_like(drop) * 3
    result = scoring.comparison(drop, size + 0.5, drop + 0.02, size)
    np.testing.assert_allclose(result["cover_gain"]["ci95"], [0.02, 0.02])
    assert result["steadier"]
    assert not scoring.comparison(drop, size + 0.51, drop + 0.02, size)["steadier"]
    assert not scoring.comparison(drop, size, drop, size)["steadier"]
    assert not scoring.comparison(drop, size, drop[::-1], size)["steadier"]


def test_pilot_average() -> None:
    """先评分再平均，不能把两份互相矛盾的概率平均成一份完美答案。"""
    sites = np.array([0, 6] * 40)
    x = np.zeros((80, 8, 40))
    pilot = Pilot(np.arange(80), np.array([]), side(sites), sites, x, x, np.ones(80))
    yes = np.eye(48)[np.where(pilot.left, 0, 7)]
    no = np.eye(48)[np.where(pilot.left, 7, 0)]
    result = scoring.human_scores(
        sites, pilot.left, [yes, no], scoring.site_order(sites)
    )
    for key in ("site_cover", "site_top", "side_top", "side_wrong", "side_auc"):
        np.testing.assert_allclose(result[key], 0.5)
    np.testing.assert_allclose(result["site_size"], 1)


def test_model_guide_cli_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """加载接入指南的最小模型并运行命令，确认续跑时跳过训练、预测和重抽。"""
    doc = (Path(__file__).parents[1] / "docs/guides/add-a-model.md").read_text()
    example = doc.split("```python\n", 1)[1].split("```", 1)[0]
    (tmp_path / "my_locator.py").write_text(example)
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = "my_locator:Prior"
    assert spec in doc
    parts = [
        Fold(i, tmp_path, np.array([5]), np.array([i]), np.zeros((48, 3)))
        for i in range(5)
    ]
    sites = np.arange(80) % 15
    x = np.zeros((80, 8, 40))
    pilot = Pilot(np.arange(80), np.array([]), side(sites), sites, x, x, np.ones(80))
    uniform = np.full((80, 48), 1 / 48, dtype=np.float32)
    monkeypatch.setattr(runner, "folds", lambda runs: parts)
    for module in (scoring, exam):
        monkeypatch.setattr(module, "pilot_data", lambda data, runs: pilot)
    monkeypatch.setattr(scoring, "wave_batch", lambda *args: {"site": sites[:40]})
    monkeypatch.setattr(
        exam, "training", lambda *args: (np.zeros((40, 16, 40)), np.arange(40))
    )
    monkeypatch.setattr(
        exam,
        "test_inputs",
        lambda root, w, part, pilot: np.zeros((80 if w == "pilot" else 40, 16, 40)),
    )
    monkeypatch.setattr(exam.Saved, "predict", lambda self, x: uniform[: len(x)])
    for world in exam.EXAMS:
        if world in ANGLES:
            continue
        for part in parts:
            save(
                audit_root(tmp_path) / world / f"fold-{part.number}.npz",
                x2=uniform if world == "pilot" else uniform[:40],
            )

    cli = CliRunner()
    cmd = ["bench", "--model", spec, "--runs", str(tmp_path)]
    first = cli.invoke(app, cmd)
    assert first.exit_code == 0, (first.output, first.exception)
    folder = tmp_path / "bench/prior"
    card = folder / "card.json"
    before = card.read_bytes()
    assert len(list(folder.glob("fold-*/*.npz"))) == 5 * 19
    assert set(json.loads(before)["scores"]) == {*WORLDS, "pilot", "mean17"}
    with np.load(folder / "fold-0/base.npz") as result:
        np.testing.assert_allclose(
            result["probability"][0], np.array([2] * 40 + [1] * 8) / 88
        )
    assert "## prior" in (tmp_path / "check/bench-tables.md").read_text()

    def unexpected(*args: object) -> None:
        """发现完整断点被重复计算时立即使测试失败。"""
        pytest.fail("完整断点不能重算")

    monkeypatch.setattr(exam, "training", unexpected)
    monkeypatch.setattr(runner, "score", unexpected)
    # 单独缺一份命名预测时，能从同折零改动恢复，无需重新拟合或重抽。
    missing = folder / "fold-3/name+30.npz"
    missing.unlink()
    resume = cli.invoke(app, cmd)
    assert resume.exit_code == 0, (resume.output, resume.exception)
    assert missing.exists() and card.read_bytes() == before

    monkeypatch.setattr(runner, "run_fold", unexpected)
    again = cli.invoke(app, cmd)
    assert again.exit_code == 0, (again.output, again.exception)
    assert card.read_bytes() == before

    identity = json.loads((folder / "model.json").read_text())
    assert identity.pop("prediction_order") == "shuffled-v1"
    (folder / "model.json").write_text(json.dumps(identity))
    with pytest.raises(ValueError, match="不同模型或版本"):
        runner.register(tmp_path, spec)

    assert "prior" not in runner.current_cards(tmp_path)
    (folder / "model.json").unlink()
    assert "prior" not in runner.current_cards(tmp_path)
    with pytest.raises(ValueError, match="缺少模型登记"):
        runner.register(tmp_path, spec)
    identity["prediction_order"] = "shuffled-v1"
    identity["physics_version"] = "old"
    (folder / "model.json").write_text(json.dumps(identity))
    assert "prior" not in runner.current_cards(tmp_path)

    # 即便有整套成绩单，也不能放过一个世界里相差一位的 cnn 存档。
    changed = uniform[:40].copy()
    changed[0, 0] = np.nextafter(changed[0, 0], np.float32(1))
    save(audit_root(tmp_path) / "entry9/fold-2.npz", x2=changed)
    broken = cli.invoke(app, cmd)
    assert broken.exit_code == 1 and "第 2 折 entry9" in broken.output


@pytest.mark.parametrize("external", [True, False])
def test_locator_receives_only_waves_and_training_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, external: bool
) -> None:
    """记录模型实际收到的所有参数，逐项核对训练输入和两类考试波形。"""
    part = Fold(2, tmp_path, np.array([1]), np.array([0]), np.zeros((48, 3)))
    rng = np.random.default_rng(4)
    pvc = rng.normal(size=(2, 40, 8, 40))
    sinus = rng.normal(size=(2, 8, 40))
    labels = np.arange(80).reshape(2, 40) % 48
    bank = Library(
        pvc, sinus, np.zeros((2, 40, 3)), labels, np.array(["a", "b"]), np.arange(2)
    )
    save(
        part.folder / "atlas.npz",
        train=part.training,
        centers=part.centers,
        labels=labels,
    )
    save(
        audit_root(tmp_path) / "base/0.npz",
        ectopic=pvc[0],
        sinus=sinus[0],
        site=labels[0],
    )
    pilot = Pilot(
        np.arange(100, 180),
        np.empty(0),
        np.ones(80, bool),
        np.arange(80) % 11,
        rng.normal(size=(80, 8, 40)),
        rng.normal(size=(80, 8, 40)),
        np.ones(80, bool),
    )
    monkeypatch.setattr(exam, "EXAMS", ("base", "pilot"))
    monkeypatch.setattr(exam, "pilot_data", lambda *_: pilot)
    monkeypatch.setattr(exam, "current_library", lambda _: (tmp_path, {}))
    monkeypatch.setattr(exam, "load_library", lambda _: bank)
    model = Mock()
    model.name = "record"
    model.predict.side_effect = [np.full((n, 48), 1 / 48) for n in (40, 80)]
    exam.examine(tmp_path, tmp_path, part, model, external=external)

    model.fit.assert_called_once()
    train, patch, fold = model.fit.call_args.args
    assert not model.fit.call_args.kwargs and fold == 2
    np.testing.assert_array_equal(train, bank.inputs(True)[40:])
    np.testing.assert_array_equal(patch, labels[1])
    expected = [
        exam_inputs(bank.inputs(True)[:40], 2, True),
        np.concatenate((pilot.ectopic, pilot.sinus), axis=1),
    ]
    for call, wave in zip(model.predict.call_args_list, expected, strict=True):
        assert len(call.args) == 1 and not call.kwargs
        actual = call.args[0]
        if external:
            assert not np.array_equal(actual, wave)
            np.testing.assert_array_equal(
                actual[actual[:, 0, 0].argsort()], wave[wave[:, 0, 0].argsort()]
            )
        else:
            np.testing.assert_array_equal(actual, wave)


def test_external_order() -> None:
    """用首个采样点记录行号，检查题序与存档行号。"""
    from unittest.mock import Mock

    rows = np.zeros((80, 16, 40))
    rows[:, 0, 0] = np.arange(len(rows))
    model = Mock()
    model.predict.side_effect = lambda x: np.eye(48)[x[:, 0, 0].astype(int) % 48]
    orders = []
    for fold, world in [(1, "base"), (1, "base"), (2, "base"), (1, "pilot")]:
        restored = exam.external_prediction(model, rows, fold, world)
        np.testing.assert_array_equal(restored, np.eye(48)[np.arange(80) % 48])
        order = model.predict.call_args.args[0][:, 0, 0]
        assert not np.array_equal(order, rows[:, 0, 0])
        orders.append(order)
    np.testing.assert_array_equal(orders[0], orders[1])
    assert all(not np.array_equal(orders[0], o) for o in orders[2:])


def test_missing_original_does_not_print_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """缺失的原件路径含记录键，旧入口也只能返回不带编号的提示。"""
    monkeypatch.setattr(exam, "pilot_ids", lambda: ["private-test-record"])
    (tmp_path / "beats").mkdir()
    (tmp_path / "beats/00.npz").touch()
    with pytest.raises(ValueError, match="试验组原件") as error:
        exam.pilot_data(tmp_path, tmp_path)
    assert "private-test-record" not in str(error.value)


def test_original_bench_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """不带子命令继续进入原版考场。"""
    monkeypatch.chdir(tmp_path)
    run = Mock()
    monkeypatch.setattr(runner, "run", run)
    result = CliRunner().invoke(app, ["bench"])
    assert result.exit_code == 0, result.exception
    run.assert_called_once()
    assert run.call_args.args[:4] == (Path("data"), Path("runs"), None, 1)
