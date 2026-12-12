"""场景检测: 基于 PySceneDetect 定位镜头切换边界。"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from fractions import Fraction
from typing import Any

from scenedetect.common import FrameTimecode
from scenedetect.video_stream import VideoStream

from .config import DetectionConfig
from .models import MediaUnit

log = logging.getLogger(__name__)


class _FFmpegPipeStream(VideoStream):
    """ffmpeg 硬件解码 + 缩放成小帧(BGR24) 的检测帧源。

    绕开 OpenCV 在 4K HEVC 上"全分辨率软解 + 全分辨率颜色转换"的瓶颈:
    实测 4K HEVC 从 ~36fps 提升到 ~240fps。硬件解码不可用时自动回退软解。
    """

    BACKEND_NAME = "ffmpeg-pipe"

    def __init__(
        self, path: str, scale: int = 320, hwaccel: str | None = "videotoolbox"
    ) -> None:
        import cv2

        self._path = path
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self._total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        sh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        self._fps = Fraction(fps).limit_denominator(100000)
        # 长边缩到 scale, 短边等比例且取偶数(ffmpeg 要求)
        if sw >= sh:
            self._out_w, self._out_h = scale, max(2, round(sh * scale / max(1, sw) / 2) * 2)
        else:
            self._out_h, self._out_w = scale, max(2, round(sw * scale / max(1, sh) / 2) * 2)
        self._frame_bytes = self._out_w * self._out_h * 3
        self._hwaccel = hwaccel if shutil.which("ffmpeg") else None
        self._proc: subprocess.Popen | None = None
        self._frame_no = 0
        self._ss: str | None = None
        self._frame_offset = 0
        self._start()

    # ---- 进程管理 ----

    def _cmd(self, hwaccel: str | None) -> list[str]:
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
        if hwaccel:
            cmd += ["-hwaccel", hwaccel]
        if self._ss:
            cmd += ["-ss", self._ss]  # 输入侧 seek(快)
        cmd += [
            "-i", self._path,
            "-vf", f"scale={self._out_w}:{self._out_h}",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ]
        return cmd

    def _start(self) -> None:
        self._close_proc()
        self._proc = subprocess.Popen(
            self._cmd(self._hwaccel),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._frame_no = self._frame_offset

    def _close_proc(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    # ---- VideoStream 接口 ----

    def read(self, decode: bool = True):
        import numpy as np

        if self._proc is None or self._proc.stdout is None:
            return False
        buf = self._proc.stdout.read(self._frame_bytes)
        if not buf or len(buf) < self._frame_bytes:
            # 硬件解码不可用(该文件/平台): 回退软解重试一次
            if self._frame_no == 0 and self._hwaccel:
                self._hwaccel = None
                self._start()
                return self.read(decode=decode)
            return False
        self._frame_no += 1
        if not decode:
            return True
        arr = np.frombuffer(buf, dtype=np.uint8)
        return arr.reshape(self._out_h, self._out_w, 3).copy()

    def reset(self) -> None:
        self._start()

    def seek(self, target, *, show_warning: bool = True) -> None:  # noqa: ARG002
        if isinstance(target, FrameTimecode):
            self._ss = f"{target.get_seconds():.3f}"
            self._frame_offset = target.get_frames()
        else:
            self._ss = str(target)
            self._frame_offset = 0
        self._start()

    def close(self) -> None:
        self._close_proc()

    @property
    def path(self) -> str:
        return self._path

    @property
    def name(self) -> str:
        return os.path.splitext(os.path.basename(self._path))[0]

    @property
    def is_seekable(self) -> bool:
        return False

    @property
    def frame_rate(self) -> Fraction:
        return self._fps

    @property
    def duration(self) -> FrameTimecode:
        return FrameTimecode(self._total, self._fps)

    @property
    def frame_size(self) -> tuple[int, int]:
        return (self._out_w, self._out_h)

    @property
    def aspect_ratio(self) -> float:
        return 1.0

    @property
    def position(self) -> FrameTimecode:
        # 第 1 帧对应 PTS 0
        return FrameTimecode(max(0, self._frame_no - 1), self._fps)

    @property
    def position_ms(self) -> float:
        return float(self.position.get_seconds() * 1000.0)

    @property
    def frame_number(self) -> int:
        return self._frame_no


def _open_stream(path: str, dcfg: DetectionConfig) -> Any:
    """按配置打开检测帧源。auto 优先 ffmpeg 硬件解码, 失败回退 opencv。"""
    from scenedetect import open_video

    backend = (getattr(dcfg, "backend", "auto") or "auto").lower()
    if backend in ("auto", "ffmpeg") and shutil.which("ffmpeg"):
        try:
            scale = int(getattr(dcfg, "detect_scale", 320) or 320)
            return _FFmpegPipeStream(path, scale=scale)
        except Exception as exc:  # pragma: no cover - 环境相关
            if backend == "ffmpeg":
                raise
            log.warning("ffmpeg 硬件解码不可用, 回退 OpenCV: %s", exc)
    return open_video(path)


def _detector_classes() -> dict[str, Any]:
    from scenedetect.detectors import AdaptiveDetector, ContentDetector, ThresholdDetector

    return {
        "content": ContentDetector,
        "adaptive": AdaptiveDetector,
        "threshold": ThresholdDetector,
    }


def _build_detector(dcfg: DetectionConfig) -> Any:
    classes = _detector_classes()
    if dcfg.method not in classes:
        raise ValueError(
            f"未知检测算法 {dcfg.method!r}, 可选: {sorted(classes)}"
        )
    cls = classes[dcfg.method]
    kwargs: dict[str, Any] = {"min_scene_len": dcfg.min_scene_len}
    if dcfg.threshold is not None:
        key = "adaptive_threshold" if dcfg.method == "adaptive" else "threshold"
        kwargs[key] = dcfg.threshold
    # luma_only 仅 content/adaptive 支持; min_content_val/window_width 仅 adaptive 支持
    if dcfg.method in ("content", "adaptive") and dcfg.luma_only:
        kwargs["luma_only"] = True
    if dcfg.method == "adaptive":
        kwargs["min_content_val"] = dcfg.min_content_val
        kwargs["window_width"] = dcfg.window_width
    return cls(**kwargs)


def _video_duration_seconds(video: Any) -> float:
    """读取视频总时长(秒), 多种属性名兜底。"""
    try:
        return float(video.duration.get_seconds())
    except Exception:
        pass
    try:
        return float(video.total_frames) / float(video.frame_rate.get_framerate())
    except Exception:
        return 0.0


def detect_scenes(path: str, dcfg: DetectionConfig, show_progress: bool = False) -> list[MediaUnit]:
    """返回视频的场景边界列表(单位秒)。"""
    from scenedetect import SceneManager

    video = _open_stream(path, dcfg)
    try:
        manager = SceneManager()
        manager.add_detector(_build_detector(dcfg))
        manager.detect_scenes(
            video=video, frame_skip=dcfg.frame_skip, show_progress=show_progress
        )
        duration = _video_duration_seconds(video)
        raw = manager.get_scene_list()
    finally:
        close = getattr(video, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    if not raw:
        # 未检测到切点: 整段视频作为一个场景
        return merge_short_scenes(
            [MediaUnit(index=0, start_time=0.0, end_time=duration)], dcfg.min_duration
        )

    scenes = [
        MediaUnit(
            index=i,
            start_time=start.get_seconds(),
            end_time=end.get_seconds(),
            frame_start=start.get_frames(),
            frame_end=end.get_frames(),
        )
        for i, (start, end) in enumerate(raw)
    ]
    return merge_short_scenes(scenes, dcfg.min_duration)


def merge_short_scenes(scenes: list[MediaUnit], min_duration: float) -> list[MediaUnit]:
    """把时长小于 ``min_duration`` 的场景并入前一个场景(去闪帧/碎片)。"""
    if not scenes:
        return scenes
    merged: list[MediaUnit] = []
    for sc in scenes:
        if not merged or (sc.duration or 0.0) >= min_duration:
            merged.append(sc)
        else:
            prev = merged[-1]
            prev.end_time = sc.end_time
            prev.frame_end = sc.frame_end
    for i, sc in enumerate(merged):
        sc.index = i
    return merged
