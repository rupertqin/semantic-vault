"""OCR Provider 冒烟测试(需要 macOS + swiftc, 否则跳过)。

只验证「图片 -> Vision -> 文本」这一层; 关键帧 PTS 与聚合逻辑见 test_ads.py。
"""
import shutil

import pytest

from semantic_vault import ads, ocr

pytestmark = pytest.mark.skipif(
    shutil.which("swiftc") is None, reason="需要 Xcode 命令行工具(swiftc)才能编译 Vision OCR"
)


def test_ocr_reads_ascii_png(tmp_path):
    cv2 = pytest.importorskip("cv2")
    numpy = pytest.importorskip("numpy")
    img = numpy.full((240, 720, 3), 255, dtype=numpy.uint8)
    # 故意用 PNG: ocr 模块会先用 OpenCV 转 JPEG 再交给 Vision
    cv2.putText(img, "1XBET BET365 CASINO", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 4)
    path = str(tmp_path / "ad.png")
    cv2.imwrite(path, img)

    pages = ocr.ocr_images([path])
    assert len(pages) == 1
    assert pages[0].error == ""
    assert pages[0].lines
    text = pages[0].text.upper().replace(" ", "")
    assert "BET365" in text


def test_ocr_result_feeds_ad_matching(tmp_path):
    cv2 = pytest.importorskip("cv2")
    numpy = pytest.importorskip("numpy")
    img = numpy.full((200, 900, 3), 255, dtype=numpy.uint8)
    cv2.putText(img, "www.bet365.com", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    path = str(tmp_path / "ad.png")
    cv2.imwrite(path, img)

    page = ocr.ocr_images([path])[0]
    matched, score = ads.match_text(page.text)
    assert score >= 1.0
    assert any(m.startswith("url:") or m.startswith("domain:") for m in matched)


def test_ocr_missing_file_is_reported(tmp_path):
    pages = ocr.ocr_images([str(tmp_path / "nope.png")])
    assert len(pages) == 1
    assert pages[0].error
