"""合成提前的宽心跳，检查噪声、单次出现和长间歇对分拍的影响。"""

import numpy as np
import pytest

from percuss.signal.beats import Cluster, choose, split
from percuss.signal.prepare import duration, prepare


def sequence(count: int, pause: bool, noise: float) -> np.ndarray:
    """窄心跳间隔八百毫秒，早搏提前三百毫秒且形态反向。"""
    t = np.arange(24000) / 2000
    y = np.zeros_like(t)
    for index, time in enumerate(np.arange(0.6, 11.5, 0.8)):
        if index in (3, 8)[:count]:
            z = (t - time + 0.3) / 0.042
            y -= 1.4 * z * np.exp(-0.5 * z * z)
        elif not (pause and index == 4):
            z = (t - time) / 0.014
            y += z * np.exp(-0.5 * z * z)
    return np.linspace(0.6, 1.5, 12)[:, None] * y + noise * np.sin(2 * np.pi * 50 * t)


@pytest.mark.parametrize(
    "count,pause,noise",
    [(2, False, 0.0), (1, False, 0.0), (1, True, 0.04), (2, True, 0.08)],
)
def test_early(count: int, pause: bool, noise: float) -> None:
    """不能把长间歇后的正常心跳选为早搏。"""
    pvc, normal = choose(split(sequence(count, pause, noise)))
    assert pvc is not None and normal is not None
    assert pvc.count == count and pvc.previous < 0.8
    assert pvc.width > normal.width + 15
    assert pvc.beat("ectopic").signal.shape == (8, 40)


def test_no_ectopic() -> None:
    """只有窄心跳或没有活动时应明确给出没有早搏。"""
    assert choose(split(sequence(0, False, 0))) == (None, None)
    assert choose(split(np.zeros((12, 12000)))) == (None, None)


def test_long_beats() -> None:
    """对照旧版分拍的固定结果，检查逐拍提取与短窗共用所选的组。"""
    from percuss.signal.beats import paired_windows

    x = sequence(2, False, 0)
    groups = split(x)
    assert [(c.count, c.start, c.end) for c in groups] == [(2, 61, 294), (12, 161, 240)]
    pvc, sinus = choose(groups)
    assert pvc is not None and sinus is not None
    assert pvc is groups[0] and sinus is groups[1]
    assert pvc.median.sum() == pytest.approx(-430.3056265878453)
    assert pvc.beat("ectopic").signal.sum() == pytest.approx(-158.06796)
    pair = paired_windows(x)
    assert pair is not None and not pair.fallback
    assert pair.pvc.shape == (2, 8, 125) and pair.normal.shape == (8, 125)
    assert np.array_equal(pair.short[:8], pvc.beat("ectopic").signal)
    assert np.array_equal(pair.short[8:], sinus.beat("sinus").signal)
    assert paired_windows(sequence(0, False, 0)) is None


def test_edge_beats() -> None:
    """截去最后一次早搏的尾部，有完整早搏时舍弃残拍，否则用组中位波形。"""
    from percuss.signal.beats import paired_windows

    for n, end in [(1, 3030), (2, 7030)]:
        pair = paired_windows(sequence(n, False, 0)[:, : end * 2])
        assert pair is not None and pair.fallback == (n == 1)
        assert pair.pvc.shape == (1, 8, 125) and np.isfinite(pair.pvc).all()


def test_unitless_windows() -> None:
    """整段换单位后，随包输入的波形、幅度比和拍数不变。"""
    from percuss.infer.waves import Waves
    from percuss.signal.beats import paired_windows

    x = sequence(2, True, 0.04)
    pair = paired_windows(x)
    assert pair is not None
    base = Waves.multiple([pair]).relative()
    assert base.amplitude.shape == (2, 1)
    for factor in (0.001, 3.7, 1000):
        other = paired_windows(x * factor)
        assert other is not None
        scaled = Waves.multiple([other]).relative()
        np.testing.assert_array_equal(scaled.offsets, base.offsets)
        np.testing.assert_allclose(scaled.x, base.x, atol=1e-6)
        np.testing.assert_allclose(scaled.amplitude, base.amplitude, atol=1e-6)
    short = paired_windows(x, compact=True)
    assert short is not None
    assert short.pvc.shape == (2, 8, 40) and short.normal.shape == (8, 40)


def test_center() -> None:
    """整体移动和改变幅度后，八导联归一波形和宽度保持不变。"""
    raw = sequence(0, False, 0)[:, 800:1800:2]
    a = prepare(raw).signal
    b = prepare(np.roll(raw * 3, 31, axis=1)).signal
    np.testing.assert_allclose(a, b, atol=1e-5)
    assert duration(a) == duration(b)
    assert np.mean(a * a) == pytest.approx(1.0)


def test_late_v1_negative() -> None:
    """让 V1 只在最后三十毫秒转负，旧窗应漏掉这一段而能量对齐窗能看到。"""
    from percuss.signal.prepare import prepare, qrs_area

    ecg = np.zeros((12, 260))
    ecg[6, 115:170] = 0.1
    ecg[6, 170:200] = -1
    assert ecg[6, 30:170].sum() > 0
    assert qrs_area(prepare(ecg).signal)[2] < 0


def test_reject_unreliable_winner() -> None:
    """候选即使得分最高也须检查边界和宽度，两个宽度门槛都允许恰好取等。"""
    wave = np.zeros((12, 460))

    def pair(base: int, width: int, valid: bool = True) -> tuple[Cluster, Cluster]:
        """早搏候选提前出现，另一组提供基准宽度。"""
        return Cluster(2, 100, 100 + width, valid, 0.4, wave), Cluster(
            4, 100, 100 + base, True, 1.4, wave
        )

    # 无效候选扣八分后仍高于基准组，不能退回选基准组。
    for groups in (pair(80, 200, False), pair(95, 109)):
        pvc, sinus = choose(list(groups))
        assert pvc is None and sinus is None
    for groups in (pair(94, 109), pair(96, 110)):
        pvc, sinus = choose(list(groups))
        assert pvc is groups[0] and sinus is groups[1]
