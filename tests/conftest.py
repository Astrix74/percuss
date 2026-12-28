"""两个离线页面共用隔离的浏览器，记录脚本错误和额外请求。"""

import json
import os
import struct
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from playwright.sync_api import Browser, Page, sync_playwright


@pytest.fixture(scope="session")
def browser() -> Iterator[Browser]:
    """整组只启动和关闭一次浏览器。每项测试仍在独立的离线上下文里运行。"""
    with sync_playwright() as engine:
        instance = engine.chromium.launch(
            channel=os.getenv("PERCUSS_BROWSER"),
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        try:
            yield instance
            assert not instance.contexts, "测试结束时仍有浏览器上下文未关闭。"
        finally:
            instance.close()


@pytest.fixture
def page(browser: Browser) -> Iterator[Page]:
    """两种页面只允许加载本地文档，网络尝试、脚本异常和控制台错误都使测试失败。"""
    current = browser.new_page(
        offline=True, has_touch=True, viewport={"width": 1280, "height": 844}
    )
    errors = []
    current.on("pageerror", lambda error: errors.append(str(error)))
    current.on(
        "console",
        lambda message: (
            errors.append(message.text) if message.type == "error" else None
        ),
    )
    current.on(
        "request",
        lambda request: (
            errors.append(request.url)
            if request.resource_type != "document"
            or not request.url.startswith("file:")
            else None
        ),
    )
    try:
        yield current
    finally:
        current.close()
    assert not errors


@pytest.fixture(scope="session")
def exploration() -> dict:
    """按发布格式独立解读互动数据，完整读取后不应剩下字节。"""
    raw = Path("viewer/explore.bin").read_bytes()
    magic, size = struct.unpack_from("<4sI", raw)
    assert magic == b"EXP2" and size % 4 == 0
    offset = size + 8
    data = json.loads(raw[8:offset])
    times = np.frombuffer(raw, dtype="<u2", offset=offset, count=2 * 192 * 2500)
    offset += times.nbytes
    data["times"] = times.reshape(2, 192, 2500)
    for world in data["worlds"]:
        rows = []
        for answer in world["answers"]:
            wave = np.frombuffer(
                raw, dtype="<i2", offset=offset, count=answer["samples"] * 8
            )
            offset += wave.nbytes
            assert answer["step"] > 0 and np.abs(wave.astype(float)).max() == 32767
            rows.append(wave.reshape(8, -1) * answer["step"])
        world["waves"] = rows
    assert offset == len(raw)
    return data
