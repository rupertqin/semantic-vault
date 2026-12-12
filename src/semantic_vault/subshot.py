"""子镜头内容分割: 在长镜头内部按累计内容变化切分。

思路: 对每个 >= min_length 的镜头, 按 gap 采样帧, 计算相邻采样帧的内容变化量
(去噪后的灰度帧差), 当"自上一个切点以来的累计变化量"超过 flux_threshold 时切一刀。
内容变化快就切得密, 变化慢就切得稀, 与固定时长切片(max_scene_len)不同。
"""
from __future__ import annotations

import logging
from typing import Any

from .config import SamplingConfig, SubshotConfig
from .features import _frame_diff_mean, _read_at, is_grayscale
from .models import MediaUnit

log = logging.getLogger(__name__)


def _split_times(fluxes: list[float], threshold: float) -> list[int]:
    """返回累计 flux 首次超阈值的切点下标。

    ``fluxes[i]`` 是第 i 个采样间隔的内容变化量; 返回的切点表示在该间隔
    结束处切开(累计变化量归零后重新累加)。
    """
    cuts: list[int] = []
    cum = 0.0
    for i, f in enumerate(fluxes):
        cum += f
        if cum >= threshold:
            cuts.append(i)
            cum = 0.0
    return cuts


def _merge_close(bounds: list[float], min_gap: float) -> list[float]:
    """去掉间隔小于 min_gap 的中间边界(保留起点与终点)。"""
    if len(bounds) < 3:
        return bounds
    out = [bounds[0]]
    for b in bounds[1:-1]:
        if b - out[-1] >= min_gap:
            out.append(b)
    out.append(bounds[-1])
    return out


def _split_one(
    cap: Any, scene: MediaUnit, fps: float, scfg: SamplingConfig, subcfg: SubshotConfig
) -> list[MediaUnit]:
    """切分单个镜头, 返回子镜头列表(时长 < min_length 的镜头原样返回)。"""
    if (scene.duration or 0.0) < subcfg.min_length:
        return [scene]

    times: list[float] = []
    frames = []
    t = scene.start_time or 0.0
    end = scene.end_time or 0.0
    while t < end:
        f = _read_at(cap, t, fps, scene)
        if f is not None:
            times.append(t)
            frames.append(f)
        t += subcfg.gap
    if len(frames) < 3:
        return [scene]

    # 黑白片颗粒会让帧差虚高, 与特征层一致地做高斯去噪
    denoise = scfg.denoise and is_grayscale(frames[0], scfg.bw_saturation)
    fluxes = [
        _frame_diff_mean(frames[i], frames[i + 1], scfg.downscale, denoise)
        for i in range(len(frames) - 1)
    ]
    cuts = _split_times(fluxes, subcfg.flux_threshold)

    bounds = [scene.start_time or 0.0] + [times[c + 1] for c in cuts] + [scene.end_time or 0.0]
    bounds = _merge_close(bounds, subcfg.min_sub_length)

    out: list[MediaUnit] = []
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        if e - s > 1e-6:
            out.append(MediaUnit(index=0, start_time=s, end_time=e))
    return out


def split_subshots(
    cap: Any,
    scenes: list[MediaUnit],
    fps: float,
    scfg: SamplingConfig,
    subcfg: SubshotConfig,
) -> list[MediaUnit]:
    """把镜头列表按内容变化切分为子镜头, 返回重新编号的单元列表。"""
    if not subcfg.enabled:
        return scenes
    out: list[MediaUnit] = []
    for sc in scenes:
        out.extend(_split_one(cap, sc, fps, scfg, subcfg))
    for i, s in enumerate(out):
        s.index = i
    return out
