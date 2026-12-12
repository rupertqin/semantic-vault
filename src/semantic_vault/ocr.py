"""OCR Provider: 包装项目内 ``tools/vision_ocr.swift``(macOS Vision)。

- 首次使用用 ``swiftc`` 编译到缓存目录(``~/.cache/semantic-vault``, 可用
  ``SEMANTIC_VAULT_CACHE`` 覆盖), 之后直接复用;
- **不引入任何 pip 依赖**(不装 ocrmac / pytesseract);
- 非 macOS 或缺 Xcode 命令行工具时抛 :class:`OcrUnavailable`, 调用方负责降级。

坐标沿用 Vision 的归一化坐标系(0~1, 原点左下)。
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import cv2

log = logging.getLogger(__name__)

_SOURCE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "tools", "vision_ocr.swift"
)
_BATCH = 16  # 单次进程处理的图片数(避免命令行过长)
_JPEG_EXTS = {".jpg", ".jpeg"}


class OcrUnavailable(RuntimeError):
    """OCR 工具不可用(非 macOS / 缺 swiftc / 编译失败)。"""


@dataclass
class OcrLine:
    text: str
    confidence: float = 0.0
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0

    @property
    def cy(self) -> float:
        """纵向中心(Vision 坐标, 越大越靠上)。"""
        return self.y + self.h / 2.0


@dataclass
class OcrPage:
    path: str
    width: int = 0
    height: int = 0
    lines: list[OcrLine] = field(default_factory=list)
    error: str = ""

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


def cache_dir() -> str:
    base = os.environ.get("SEMANTIC_VAULT_CACHE")
    if not base:
        base = os.path.join(os.path.expanduser("~"), ".cache", "semantic-vault")
    return base


def binary_path() -> str:
    return os.path.join(cache_dir(), "vision_ocr")


def ensure_binary(force: bool = False) -> str:
    """编译(或复用)Swift OCR 可执行文件, 返回路径。"""
    if not os.path.exists(_SOURCE):
        raise OcrUnavailable(f"缺少 OCR 源文件: {_SOURCE}")
    compiler = shutil.which("swiftc")
    if not compiler:
        raise OcrUnavailable("未找到 swiftc(需要 Xcode 命令行工具: xcode-select --install)")
    dst = binary_path()
    if not force and os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(_SOURCE):
        return dst
    os.makedirs(cache_dir(), exist_ok=True)
    tmp = f"{dst}.{os.getpid()}.tmp"
    started = time.time()
    proc = subprocess.run(
        [compiler, "-O", "-o", tmp, _SOURCE], capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise OcrUnavailable(f"swiftc 编译失败: {proc.stderr.strip()[:600]}")
    os.replace(tmp, dst)
    log.info("已编译 OCR 工具 %s (%.1fs)", dst, time.time() - started)
    return dst


def _chunks(items: Sequence[str], size: int) -> Iterable[Sequence[str]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _to_jpeg(paths: Sequence[str], tmpdir: str) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """把非 JPEG 图转成 JPEG 再给 Vision。

    macOS 26 + Swift 6.3 工具链编出的二进制通过 ImageIO 解 PNG 会直接 SIGBUS
    (系统自带 sips 正常, 属环境/编解码器问题), 所以这里统一用 OpenCV 先转 JPEG。
    """
    converted: list[str] = []
    origin: dict[str, str] = {}
    errors: dict[str, str] = {}
    for i, path in enumerate(paths):
        ext = os.path.splitext(path)[1].lower()
        if ext in _JPEG_EXTS:
            converted.append(path)
            origin[path] = path
            continue
        img = cv2.imread(path)
        if img is None:
            errors[path] = "cannot read image"
            continue
        dst = os.path.join(tmpdir, f"ocr_{i:04d}.jpg")
        if not cv2.imwrite(dst, img, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
            errors[path] = "cannot convert to jpeg"
            continue
        converted.append(dst)
        origin[dst] = path
    return converted, origin, errors


def ocr_images(
    paths: Sequence[str],
    langs: Optional[Sequence[str]] = None,
    binary: Optional[str] = None,
) -> list[OcrPage]:
    """批量识别图片文字; 顺序与 ``paths`` 一致。"""
    paths = list(paths)
    if not paths:
        return []
    exe = binary or ensure_binary()
    pages: list[OcrPage] = []
    with tempfile.TemporaryDirectory(prefix="sv_ocr_") as tmpdir:
        converted, origin, errors = _to_jpeg(paths, tmpdir)
        for path, err in errors.items():
            log.warning("OCR 跳过 %s: %s", path, err)
            pages.append(OcrPage(path=path, error=err))
        for chunk in _chunks(converted, _BATCH):
            cmd = [exe]
            if langs:
                cmd += ["--langs", ",".join(langs)]
            cmd += list(chunk)
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0 and not proc.stdout.strip():
                raise OcrUnavailable(f"vision_ocr 执行失败: {proc.stderr.strip()[:400]}")
            for raw in proc.stdout.splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                reported = data.get("path", "")
                page = OcrPage(
                    path=origin.get(reported, reported),
                    width=int(data.get("width") or 0),
                    height=int(data.get("height") or 0),
                    error=data.get("error", ""),
                )
                if page.error:
                    log.warning("OCR 失败 %s: %s", page.path, page.error)
                for item in data.get("lines") or []:
                    text = (item.get("text") or "").strip()
                    if not text:
                        continue
                    page.lines.append(
                        OcrLine(
                            text=text,
                            confidence=float(item.get("confidence") or 0.0),
                            x=float(item.get("x") or 0.0),
                            y=float(item.get("y") or 0.0),
                            w=float(item.get("w") or 0.0),
                            h=float(item.get("h") or 0.0),
                        )
                    )
                pages.append(page)
    return pages


def ocr_text(paths: Sequence[str], langs: Optional[Sequence[str]] = None) -> list[str]:
    """只取文本的便捷封装(失败返回空串, 不抛异常)。"""
    try:
        return [p.text for p in ocr_images(paths, langs=langs)]
    except OcrUnavailable as exc:
        log.warning("OCR 不可用, 跳过: %s", exc)
        return ["" for _ in paths]
