"""画面文字事实: 采样帧 OCR → 行数 / 逐帧行框(JSON)。

**只产事实, 不做判定**。广告命中、文字卡、文字量、贴底字幕带全部由
:mod:`semantic_video.screen` 在同一份行框上判, 这里只负责把画面读成「有哪些行、
每行在哪」——判定与事实分开, 换阈值/词表才能零 OCR 重判。

``ocr_frames`` 契约(:mod:`semantic_video.screen` 消费)::

    {"v": 1, "frames": [
        {"t": 6731.73,
         "lines": [{"text": "HOD Propmaker", "x": 0.041, "y": 0.132, "w": 0.184, "h": 0.021}]}
    ]}

- ``t`` 是**绝对秒**(片内时间), 生成侧按 ``t < end`` 过滤, 保住「只看要用的前 N 秒」语义;
- ``x/y/w/h`` 按画面宽高归一化, ``y`` **从上往下**, ``x/y`` 是行框**左上角**
  (Vision 的 boundingBox 原点在左下, 这里翻过来, 免得消费方各自转换);
- 不做置信度过滤: 生成侧广告词匹配本来就不看置信度, 过滤会让两侧结论不一致。

OCR 不可用 / 全部帧失败时返回空事实(``ocr_frames == ""``), 由 db 层写成 NULL
—— ``screen_version`` 为 NULL 表示「没判过」, 生成侧据此跳过该切片; 失败不抛异常,
不让事实增强拖垮整条视频的分析。
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from . import ocr as ocrmod
from .config import OcrConfig

log = logging.getLogger(__name__)

FACTS_VERSION = 1

# OCR 工具缺失是环境问题, 每个单元都打一条 warning 会把日志刷满(一条片子几百个单元)
_ocr_warned = False


@dataclass
class TextFacts:
    """一个单元的画面文字事实; ``ocr_frames == ""`` 表示没算过。"""

    text_lines: int = 0              # 采样帧里最多的 OCR 行数(演职员表这类满屏文字靠它)
    ocr_frames: str = ""             # 逐帧行框 JSON; 空 = 没算过


def _thin(frames: Sequence[tuple[float, np.ndarray]], n: int) -> list[tuple[float, np.ndarray]]:
    """帧数超过 ``n`` 时按等间隔抽稀(采样帧本身已是时间等距, 再抽仍均匀)。"""
    frames = list(frames)
    if n <= 0 or len(frames) <= n:
        return frames
    idx = np.linspace(0, len(frames) - 1, n)
    picked: list[tuple[float, np.ndarray]] = []
    seen: set[int] = set()
    for raw in idx:
        i = int(round(float(raw)))
        if i in seen:
            continue
        seen.add(i)
        picked.append(frames[i])
    return picked


def _resize(frame: np.ndarray, max_side: int) -> np.ndarray:
    """缩到长边 ``max_side``: Vision 耗时随像素数增长, 4K 原尺寸一帧要 1~2.5s。

    实测 1280 与 4K 原尺寸的行数/文本完全一致; 640 会从 39/44 行掉到 29/21 行并乱码,
    所以这个值不要低于 960。
    """
    h, w = frame.shape[:2]
    side = max(h, w)
    if max_side <= 0 or side <= max_side:
        return frame
    scale = max_side / float(side)
    return cv2.resize(
        frame, (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _line_dict(line: "ocrmod.OcrLine") -> dict[str, Any]:
    """OcrLine(Vision 坐标, 原点左下) → 契约里的行框(原点左上, y 向下)。"""
    h = _clamp01(line.h)
    return {
        "text": line.text,
        "x": round(_clamp01(line.x), 3),
        "y": round(_clamp01(1.0 - float(line.y) - float(line.h)), 3),
        "w": round(_clamp01(line.w), 3),
        "h": round(h, 3),
    }


def _ocr_pages(
    frames: Sequence[tuple[float, np.ndarray]], cfg: OcrConfig
) -> tuple[list[Optional["ocrmod.OcrPage"]], list[tuple[float, np.ndarray]]]:
    """把帧缩到 OCR 尺寸后批量识别; 返回与 ``frames`` 对齐的 page 列表。

    批量走一次 ``ocr.ocr_images``(内部按 16 张分块), 帧间不共享 seek —— 帧是调用方
    已经解出来的, 这里只花 OCR 时间。
    """
    max_side = int(cfg.video_max_side or 0)
    with tempfile.TemporaryDirectory(prefix="sv_facts_") as tmpdir:
        paths: list[str] = []
        kept: list[tuple[float, np.ndarray]] = []
        for i, (t, frame) in enumerate(frames):
            path = os.path.join(tmpdir, f"f{i:03d}.jpg")
            if not cv2.imwrite(path, _resize(frame, max_side), [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
                log.warning("画面文字事实: 帧写盘失败 %.2fs, 跳过", t)
                continue
            paths.append(path)
            kept.append((t, frame))
        if not paths:
            return [], []
        pages = ocrmod.ocr_images(paths, langs=cfg.langs)
    by_path = {page.path: page for page in pages}
    return [by_path.get(path) for path in paths], kept


def analyze_frames(
    frames: Sequence[tuple[float, np.ndarray]], cfg: OcrConfig
) -> TextFacts:
    """采样帧 → 文字事实; 失败/不可用时返回空事实(不抛异常)。

    参数:
        frames (Sequence[tuple[float, np.ndarray]]): ``features.sample_scene_frames``
            的结果(绝对秒 + 全分辨率帧)
        cfg (OcrConfig): ``video_frames`` 控制用几帧, ``video_max_side`` 控制 OCR 前缩放

    返回:
        TextFacts: ``ocr_frames`` 为空表示没算过, db 层会写 NULL,
        ``screen_version`` 也就不会写(生成侧按「没判过」跳过)
    """
    if not cfg.enabled or not frames:
        return TextFacts()
    picks = _thin(frames, int(cfg.video_frames or 0))
    if not picks:
        return TextFacts()
    try:
        pages, kept = _ocr_pages(picks, cfg)
    except ocrmod.OcrUnavailable as exc:
        global _ocr_warned
        if not _ocr_warned:
            log.warning("OCR 不可用, 跳过画面文字事实(后续单元不再重复提示): %s", exc)
            _ocr_warned = True
        return TextFacts()
    except Exception as exc:  # 事实是增强项: 失败降级, 别中断整条视频的分析
        log.warning("画面文字事实计算失败(%s): %s", type(exc).__name__, exc)
        return TextFacts()

    frames_json: list[dict[str, Any]] = []
    failures = 0
    for (t, _frame), page in zip(kept, pages):
        if page is None or page.error:
            failures += 1
            continue
        frames_json.append({
            "t": round(float(t), 3),
            "lines": [_line_dict(line) for line in page.lines],
        })
    if not frames_json:
        log.warning("画面文字事实: %d 帧 OCR 全部失败, 该单元留给生成侧抽帧", len(picks))
        return TextFacts()
    if failures:
        log.debug("画面文字事实: %d/%d 帧 OCR 失败, 按成功帧计算", failures, len(picks))

    payload = {"v": FACTS_VERSION, "frames": frames_json}
    return TextFacts(
        text_lines=max(len(item["lines"]) for item in frames_json),
        ocr_frames=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
    )
