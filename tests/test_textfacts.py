"""画面文字事实: 行数 / 逐帧行框 JSON 契约, 以及 OCR 失败降级。

字幕带、文字卡、广告、文字量都是 :mod:`semantic_vault.screen` 在同一份行框上的判定
(见 test_screen.py), 这里只断言事实本身的契约。
"""
import json

import numpy as np
import pytest

from semantic_vault import ocr as ocrmod
from semantic_vault import textfacts
from semantic_vault.config import OcrConfig


def _frames(n=3, w=320, h=180):
    return [(float(i), np.zeros((h, w, 3), dtype=np.uint8)) for i in range(n)]


def _page(path, lines):
    page = ocrmod.OcrPage(path=path, width=320, height=180)
    for text, y, h in lines:
        # Vision 坐标: 原点左下, y 是底边
        page.lines.append(ocrmod.OcrLine(text=text, confidence=0.5, x=0.1, y=y, w=0.4, h=h))
    return page


def test_line_dict_flips_to_top_down():
    line = ocrmod.OcrLine(text="字幕", x=0.1, y=0.05, w=0.4, h=0.06)
    item = textfacts._line_dict(line)
    assert item["text"] == "字幕"
    assert item["x"] == pytest.approx(0.1, abs=1e-3)
    # 底边 0.05 + 高 0.06 -> 顶边距底部 0.11 -> 从上往下 0.89
    assert item["y"] == pytest.approx(0.89, abs=1e-3)
    assert item["h"] == pytest.approx(0.06, abs=1e-3)


def test_analyze_frames_contract(monkeypatch):
    calls = []

    def fake_ocr(paths, langs=None, binary=None):
        calls.append(list(paths))
        return [
            # 第 1 帧: 顶部标题 + 底部字幕
            _page(paths[0], [("标题", 0.9, 0.08), ("台词", 0.05, 0.06), ("第二行", 0.03, 0.05)]),
            # 第 2 帧: 只有底部字幕
            _page(paths[1], [("台词", 0.05, 0.06)]),
        ]

    monkeypatch.setattr(textfacts.ocrmod, "ocr_images", fake_ocr)
    facts = textfacts.analyze_frames(_frames(2), OcrConfig())

    assert facts.text_lines == 3                     # 帧间最多行数
    payload = json.loads(facts.ocr_frames)
    assert payload["v"] == textfacts.FACTS_VERSION
    assert [f["t"] for f in payload["frames"]] == [0.0, 1.0]
    first = payload["frames"][0]["lines"][0]
    assert set(first) == {"text", "x", "y", "w", "h"}
    assert first["y"] == pytest.approx(0.02, abs=1e-3)   # 0.9 底边 + 0.08 高
    assert len(calls) == 1                            # 批量一次, 不逐帧起进程


def test_analyze_frames_honours_video_frames(monkeypatch):
    seen = []

    def fake_ocr(paths, langs=None, binary=None):
        seen.extend(paths)
        return [_page(p, []) for p in paths]

    monkeypatch.setattr(textfacts.ocrmod, "ocr_images", fake_ocr)
    facts = textfacts.analyze_frames(_frames(6), OcrConfig(video_frames=2))
    assert len(json.loads(facts.ocr_frames)["frames"]) == 2
    assert len(seen) == 2


def test_analyze_frames_missing_when_disabled_or_empty(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("不该调用 OCR")

    monkeypatch.setattr(textfacts.ocrmod, "ocr_images", boom)
    assert textfacts.analyze_frames([], OcrConfig()).ocr_frames == ""
    assert textfacts.analyze_frames(_frames(2), OcrConfig(enabled=False)).ocr_frames == ""


def test_analyze_frames_degrades_when_ocr_unavailable(monkeypatch):
    def unavailable(*args, **kwargs):
        raise ocrmod.OcrUnavailable("no swiftc")

    monkeypatch.setattr(textfacts.ocrmod, "ocr_images", unavailable)
    facts = textfacts.analyze_frames(_frames(2), OcrConfig())
    assert facts.ocr_frames == ""          # 空 = 没算过, db 写 NULL, 生成侧回退抽帧
    assert facts.text_lines == 0


def test_analyze_frames_empty_when_all_frames_failed(monkeypatch):
    def failed(paths, langs=None, binary=None):
        return [ocrmod.OcrPage(path=p, error="cannot read") for p in paths]

    monkeypatch.setattr(textfacts.ocrmod, "ocr_images", failed)
    assert textfacts.analyze_frames(_frames(2), OcrConfig()).ocr_frames == ""


def test_resize_caps_long_side():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    small = textfacts._resize(frame, 1280)
    assert max(small.shape[:2]) == 1280
    assert small.shape[1] / small.shape[0] == pytest.approx(1920 / 1080, abs=1e-2)
    assert textfacts._resize(frame, 0) is frame
