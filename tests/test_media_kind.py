"""媒体类型分派与元数据探测测试。"""
import shutil
import struct
import wave

import cv2
import numpy as np
import pytest

from semantic_vault import media


def _write_wav(path, seconds=1.0, sr=16000):
    t = np.arange(int(sr * seconds)) / sr
    pcm = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(pcm.tobytes())


def _write_png(path, w=40, h=20):
    img = np.full((h, w, 3), 90, dtype=np.uint8)
    assert cv2.imwrite(str(path), img)


def test_kind_for_extensions():
    assert media.kind_for("/v/a.MP4") == "video"
    assert media.kind_for("/v/a.mov") == "video"
    assert media.kind_for("/v/a.flac") == "audio"
    assert media.kind_for("/v/a.m4a") == "audio"
    assert media.kind_for("/v/a.JPG") == "image"
    assert media.kind_for("/v/a.webp") == "image"
    assert media.kind_for("/v/a.avif") == "image"      # 相册导出常见, 漏了会被静默跳过
    assert media.kind_for("/v/a.HEIC") == "image"
    assert media.kind_for("/v/a.txt") is None


def test_probe_image_reads_size(tmp_path):
    path = tmp_path / "p.png"
    _write_png(path)
    info = media.probe_image(str(path))
    assert info.kind == "image"
    assert (info.width, info.height) == (40, 20)
    assert info.duration is None
    assert info.size_bytes > 0


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="需要 ffprobe")
def test_probe_audio_reads_metadata(tmp_path):
    path = tmp_path / "a.wav"
    _write_wav(path)
    info = media.probe_audio(str(path))
    assert info.kind == "audio"
    assert info.duration == pytest.approx(1.0, abs=0.1)
    assert info.sample_rate == 16000
    assert info.channels == 1
    assert info.has_audio is True


def test_probe_audio_degrades_without_ffprobe(monkeypatch, tmp_path):
    path = tmp_path / "a.wav"
    _write_wav(path)
    monkeypatch.setattr(media, "_ffprobe", lambda p: None)
    info = media.probe_audio(str(path))
    assert info.kind == "audio"
    assert info.duration is None
    assert info.size_bytes > 0


def _jpeg_with_orientation(path, orientation=6):
    _write_png(path, w=40, h=20)
    img = cv2.imread(str(path))
    assert img is not None
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    tiff = (
        b"II" + b"\x2a\x00" + struct.pack("<I", 8)
        + struct.pack("<H", 1)
        + struct.pack("<HHI", 0x0112, 3, 1)
        + struct.pack("<H", orientation) + b"\x00\x00"
        + struct.pack("<I", 0)
    )
    payload = b"Exif\x00\x00" + tiff
    app1 = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    data = bytes(buf.tobytes())
    path.write_bytes(data[:2] + app1 + data[2:])


def test_exif_orientation_rotates_image(tmp_path):
    path = tmp_path / "rot.jpg"
    _jpeg_with_orientation(path, 6)
    assert media.exif_orientation(str(path)) == 6
    img = media.read_image(str(path))
    assert img is not None
    # 原图 40x20, orientation 6 -> 顺时针 90 度 -> 20x40
    assert img.shape[:2] == (40, 20)
    info = media.probe_image(str(path))
    assert (info.width, info.height) == (20, 40)   # 元数据也按摆正后的方向


def test_read_image_missing_returns_none(tmp_path):
    assert media.read_image(str(tmp_path / "nope.png")) is None
