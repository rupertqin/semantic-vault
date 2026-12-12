"""媒体探测与分派: 按扩展名判断媒体类型, 读取文件级元数据。

- 视频沿用 OpenCV(见 :func:`features.probe_video`);
- 音频/图片用 ``ffprobe -of json`` 读时长/采样率/声道/宽高/编码;
- ffprobe 缺失时用 OpenCV 与文件大小兜底, 并在日志里提示降级;
- 图片读取会按 EXIF Orientation 旋转(手写 APP1 解析, 不引入 Pillow)。
"""
from __future__ import annotations

import json
import logging
import mimetypes
import os
import shutil
import subprocess
from typing import Any, Optional

import cv2
import numpy as np

from .models import KIND_AUDIO, KIND_IMAGE, KIND_VIDEO, AssetInfo

log = logging.getLogger(__name__)

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts", ".flv", ".wmv", ".mpg", ".mpeg")
AUDIO_EXTS = (".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".aiff", ".aif", ".wma")
IMAGE_EXTS = (
    ".jpg", ".jpeg", ".jfif", ".png", ".webp", ".avif", ".heic", ".heif",
    ".bmp", ".tif", ".tiff", ".gif",
)

_KIND_EXTS = {
    KIND_VIDEO: VIDEO_EXTS,
    KIND_AUDIO: AUDIO_EXTS,
    KIND_IMAGE: IMAGE_EXTS,
}

# 目录递归展开用(analyze <目录>)
ALL_EXTS = VIDEO_EXTS + AUDIO_EXTS + IMAGE_EXTS


def kind_for(path: str) -> Optional[str]:
    """按扩展名判断媒体类型; 不支持的返回 None。"""
    ext = os.path.splitext(path)[1].lower()
    for kind, exts in _KIND_EXTS.items():
        if ext in exts:
            return kind
    return None


def _ffprobe(path: str) -> Optional[dict[str, Any]]:
    exe = shutil.which("ffprobe")
    if not exe:
        return None
    cmd = [
        exe, "-v", "error", "-show_format", "-show_streams",
        "-of", "json", path,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None


def _float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> Optional[int]:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _base_info(path: str, kind: str) -> AssetInfo:
    return AssetInfo(
        path=path,
        name=os.path.basename(path),
        kind=kind,
        mime=mimetypes.guess_type(path)[0] or "",
        size_bytes=os.path.getsize(path) if os.path.exists(path) else 0,
    )


def probe_audio(path: str) -> AssetInfo:
    """读取音频文件元数据(时长/采样率/声道/码率)。"""
    info = _base_info(path, KIND_AUDIO)
    data = _ffprobe(path)
    if data is None:
        log.warning("ffprobe 不可用, 音频元数据降级(仅文件大小): %s", path)
        return info
    fmt = data.get("format") or {}
    info.duration = _float(fmt.get("duration"))
    info.bitrate = _int(fmt.get("bit_rate"))
    for stream in data.get("streams") or []:
        if stream.get("codec_type") != "audio":
            continue
        info.sample_rate = _int(stream.get("sample_rate")) or info.sample_rate
        info.channels = _int(stream.get("channels")) or info.channels
        info.bitrate = info.bitrate or _int(stream.get("bit_rate"))
        info.meta["codec"] = stream.get("codec_name") or ""
        break
    info.has_audio = True
    return info


def probe_image(path: str) -> AssetInfo:
    """读取图片元数据(宽高); 没有时间轴, duration 保持 None。"""
    info = _base_info(path, KIND_IMAGE)
    data = _ffprobe(path)
    if data is None:
        log.warning("ffprobe 不可用, 图片宽高改用 OpenCV 读取: %s", path)
    else:
        for stream in data.get("streams") or []:
            if stream.get("codec_type") == "video":
                info.width = _int(stream.get("width")) or 0
                info.height = _int(stream.get("height")) or 0
                info.meta["codec"] = stream.get("codec_name") or ""
                break
        fmt = data.get("format") or {}
        info.meta["format"] = fmt.get("format_name") or ""
    if info.width <= 0 or info.height <= 0:
        img = read_image(path)
        if img is not None:
            info.height, info.width = img.shape[:2]
    elif exif_orientation(path) in (5, 6, 7, 8):
        # ffprobe 报的是存储方向, 摆正后宽高互换
        info.width, info.height = info.height, info.width
    return info


# ---- 图片读取(EXIF Orientation) ----

def _parse_tiff_orientation(buf: bytes) -> int:
    if len(buf) < 8:
        return 1
    if buf[:2] == b"II":
        endian = "<"
    elif buf[:2] == b"MM":
        endian = ">"
    else:
        return 1
    import struct

    try:
        offset = struct.unpack(endian + "I", buf[4:8])[0]
        if offset + 2 > len(buf):
            return 1
        count = struct.unpack(endian + "H", buf[offset:offset + 2])[0]
        pos = offset + 2
        for _ in range(count):
            if pos + 12 > len(buf):
                break
            tag, _typ, _cnt = struct.unpack(endian + "HHI", buf[pos:pos + 8])
            if tag == 0x0112:
                return struct.unpack(endian + "H", buf[pos + 8:pos + 10])[0]
            pos += 12
    except (struct.error, IndexError):
        return 1
    return 1


def exif_orientation(path: str) -> int:
    """读 JPEG 的 EXIF Orientation(1~8); 非 JPEG 或解析失败返回 1。"""
    try:
        with open(path, "rb") as fh:
            data = fh.read(2 * 1024 * 1024)
    except OSError:
        return 1
    if data[:2] != b"\xff\xd8":
        return 1
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        seglen = int.from_bytes(data[i + 2:i + 4], "big")
        if marker == 0xE1 and data[i + 4:i + 10] == b"Exif\x00\x00":
            return _parse_tiff_orientation(data[i + 10:i + 2 + seglen])
        if seglen <= 0:
            break
        i += 2 + seglen
    return 1


def _apply_orientation(img: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 2:
        return cv2.flip(img, 1)
    if orientation == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if orientation == 4:
        return cv2.flip(img, 0)
    if orientation == 5:
        return cv2.flip(cv2.transpose(img), 1)
    if orientation == 6:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv2.flip(cv2.transpose(img), 0)
    if orientation == 8:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def read_image(path: str) -> Optional[np.ndarray]:
    """读图片并按 EXIF Orientation 摆正(手机竖拍照片不会躺倒)。

    必须 ``IMREAD_IGNORE_ORIENTATION``: OpenCV 3.4.1+ 默认会在 imread 里应用一次
    EXIF 旋转, 再叠加本函数的手动旋转会转两次(竖图变横图)。
    """
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    img = cv2.imread(path, flags)
    if img is None:
        return None
    orientation = exif_orientation(path)
    return _apply_orientation(img, orientation) if orientation != 1 else img
