"""输出: ffmpeg 切片导出 + CSV/JSON 导出。"""
from __future__ import annotations

import csv
import json
import logging
import os
import shutil
import subprocess
from typing import Any, Optional

from .config import Config
from .models import KIND_IMAGE, KIND_VIDEO, MediaUnit, UnitResult

log = logging.getLogger(__name__)


def _safe_name(name: str) -> str:
    stem = os.path.splitext(name)[0]
    keep = [ch if (ch.isalnum() or ch in "-_") else "_" for ch in stem]
    return "".join(keep) or "asset"


def output_dir(cfg: Config, asset_name: str) -> str:
    d = os.path.join(cfg.output.dir, _safe_name(asset_name))
    os.makedirs(d, exist_ok=True)
    return d


def cut_clip(src: str, start: float, duration: float, dst: str, ffmpeg: str) -> None:
    """流拷贝切出片段(不重编码, 快; 切点对齐关键帧)。"""
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.3f}", "-i", src,
        "-t", f"{duration:.3f}",
        "-c", "copy", "-avoid_negative_ts", "make_zero",
        dst,
    ]
    subprocess.run(cmd, check=True)


def extract_one(src: str, unit: MediaUnit, dst: str, ffmpeg: Optional[str], kind: str) -> bool:
    """按单元范围导出: 图片复制一份, 视频/音频按时间切一段。"""
    if kind == KIND_IMAGE:
        os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
        shutil.copy2(src, dst)
        return True
    if not ffmpeg:
        log.warning("未找到 ffmpeg, 跳过切片")
        return False
    start = unit.start_time or 0.0
    duration = unit.duration or 0.0
    cut_clip(src, start, duration, dst, ffmpeg)
    return True


def extract_clips(path: str, results: list[UnitResult], cfg: Config) -> None:
    """按单元边界切出片段, 并把路径写回 result.clip_path(源文件不动)。"""
    ffmpeg = shutil.which(cfg.output.ffmpeg)
    out_dir = output_dir(cfg, os.path.basename(path))
    ext = cfg.output.extract_format.lstrip(".")
    for r in results:
        dst = os.path.join(out_dir, f"{cfg.output.extract_prefix}_{r.unit.index:03d}.{ext}")
        if not extract_one(path, r.unit, dst, ffmpeg, KIND_VIDEO):
            continue
        r.clip_path = dst


def export_rows(rows: list[dict[str, Any]], out_path: str, fmt: str = "csv") -> None:
    """把单元查询结果导出为 CSV 或 JSON。"""
    directory = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(directory, exist_ok=True)
    if fmt == "json":
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, ensure_ascii=False, indent=2, default=str)
        return
    if not rows:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write("")
        return
    data = []
    for r in rows:
        d = dict(r)
        d["tags"] = ",".join(d.get("tags") or [])
        data.append(d)
    fieldnames = list(data[0].keys())
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)
