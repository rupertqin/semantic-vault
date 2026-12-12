"""特征提取: 视觉(亮度/饱和度/运动/人脸/文字) + 音频(能量/过零率)。"""
from __future__ import annotations

import logging
import mimetypes
import os
import shutil
import subprocess
from typing import Optional

import cv2
import numpy as np

from .config import AudioConfig, SamplingConfig
from .models import KIND_VIDEO, AssetInfo, MediaUnit, UnitFeatures

log = logging.getLogger(__name__)


def probe_video(path: str) -> tuple[AssetInfo, cv2.VideoCapture]:
    """打开视频并读取静态信息。"""
    # 先分辨「路径不存在」和「解码打不开」: 前者多半是特殊字符(& 空格 括号 全角标点)
    # 在复制/粘贴途中被 shell 或剪贴板吃掉, 报错时要说清楚, 否则会误以为是编码问题。
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"文件不存在: {path}\n"
            "提示: 路径里的 & 、空格、括号、全角标点需要整体加引号; "
            "建议直接用通配符让它自己展开, 例如: semantic-vault analyze ~/Downloads/关键字*.mkv"
        )
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(
            f"OpenCV 打不开视频(编码可能不受支持): {path}\n"
            f"可先用 ffprobe 确认: ffprobe -v error -show_entries stream=codec_name {path!r}"
        )
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = (total / fps) if fps else 0.0
    info = AssetInfo(
        path=path,
        name=os.path.basename(path),
        kind=KIND_VIDEO,
        width=width,
        height=height,
        fps=fps,
        total_frames=total,
        duration=duration,
        mime=mimetypes.guess_type(path)[0] or "",
        size_bytes=os.path.getsize(path),
    )
    return info, cap


def _resize(frame: np.ndarray, long_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = long_side / max(h, w)
    if scale >= 1.0:
        return frame
    return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))


def is_grayscale(bgr: np.ndarray, threshold: float = 8.0) -> bool:
    """判断单帧(BGR)是否黑白: 平均饱和度低于阈值。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return bool(hsv[:, :, 1].mean() < threshold)


def probe_grayscale(cap: cv2.VideoCapture, threshold: float = 8.0) -> bool:
    """采样若干帧判断视频是否黑白(用于检测端 luma_only 预检)。

    抽样位置 10%/50%/90%, 全部抽中帧均为黑白才返回 True(彩色片偶有
    低饱和镜头不至于误判)。读不到帧则返回 False。
    """
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fracs = (0.1, 0.5, 0.9) if total > 0 else (0.0,)
    checked = 0
    for f in fracs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * f))
        ok, frame = cap.read()
        if not ok:
            continue
        checked += 1
        if not is_grayscale(frame, threshold):
            return False
    return checked > 0


def _edge_ratio(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 50, 150)
    return float((edges > 0).mean())


def _read_at(cap: cv2.VideoCapture, t: float, fps: float, unit: MediaUnit) -> Optional[np.ndarray]:
    """读取 t 时刻的帧, 帧号严格落在单元范围内, 越界返回 None。"""
    last_fno = max(0, int(round((unit.end_time or 0.0) * fps)) - 1)
    fno = min(last_fno, int(round(t * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
    ok, frame = cap.read()
    return frame if ok else None


def sample_scene_frames(
    cap: cv2.VideoCapture, scene: MediaUnit, fps: float, scfg: SamplingConfig,
    n: Optional[int] = None,
) -> list[tuple[float, np.ndarray]]:
    """按时间等距采样场景帧, 返回 ``[(时刻秒, 帧)]``。

    每帧都要 ``cap.set`` 随机定位(4K HEVC 实测约 0.45s/帧), 因此同一场景只应采一次:
    特征计算与 caption 描述复用这批帧, caption 不再为"中点帧"单独 seek。

    采样时刻里会**强制包含场景中点**(把离中点最近的那个等距点挪到中点),
    这样 caption 复用的就是原来那个"时间中点精确帧", 描述不会因为换帧而改变。
    """
    n = max(1, int(n if n is not None else scfg.max_frames))
    start = scene.start_time or 0.0
    end = scene.end_time if scene.end_time is not None else start
    dur = scene.duration or 0.0
    mid = start + dur / 2.0
    if dur <= 0 or n == 1:
        times = [mid]
    else:
        times = list(np.linspace(start, end - 1e-3, n))
        k = int(np.argmin([abs(t - mid) for t in times]))
        times[k] = mid
    out: list[tuple[float, np.ndarray]] = []
    for t in times:
        frame = _read_at(cap, t, fps, scene)
        if frame is not None:
            out.append((float(t), frame))
    return out


def _sample_frames(
    cap: cv2.VideoCapture, scene: MediaUnit, fps: float, scfg: SamplingConfig,
    n: Optional[int] = None,
) -> list[np.ndarray]:
    return [f for _, f in sample_scene_frames(cap, scene, fps, scfg, n)]


def _frame_diff_mean(
    f1: np.ndarray, f2: np.ndarray, downscale: int, denoise: bool = False
) -> float:
    """两帧(BGR)缩放转灰度后求平均帧差; denoise 时先高斯去噪抑制颗粒。"""
    g1 = cv2.cvtColor(_resize(f1, downscale), cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(_resize(f2, downscale), cv2.COLOR_BGR2GRAY)
    if denoise:
        g1 = cv2.GaussianBlur(g1, (3, 3), 0)
        g2 = cv2.GaussianBlur(g2, (3, 3), 0)
    return float(cv2.absdiff(g1, g2).mean())


def _flow_features(
    f1: np.ndarray, f2: np.ndarray, downscale: int, denoise: bool = False
) -> tuple[float, float, float, float]:
    """两帧间求帧差 + 光流统计, 返回 (diff, mag, coherence, radial)。

    - diff: 平均灰度帧差(运动量)
    - mag: 光流平均幅值
    - coherence: |平均流向| / 平均幅值 (0~1, 越接近 1 越像整体平移=摇/移)
    - radial: 流向与"图像中心向外"方向的点积 / 平均幅值 (-1~1, 正=推/放大)
    """
    g1 = cv2.cvtColor(_resize(f1, downscale), cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(_resize(f2, downscale), cv2.COLOR_BGR2GRAY)
    if denoise:
        g1 = cv2.GaussianBlur(g1, (3, 3), 0)
        g2 = cv2.GaussianBlur(g2, (3, 3), 0)
    diff = float(cv2.absdiff(g1, g2).mean())
    flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    u = flow[..., 0].astype(np.float32)
    v = flow[..., 1].astype(np.float32)
    mag = np.sqrt(u * u + v * v)
    mean_mag = float(mag.mean())
    if mean_mag < 1e-6:
        return diff, 0.0, 0.0, 0.0
    coherence = float(np.sqrt(float(u.mean()) ** 2 + float(v.mean()) ** 2) / mean_mag)
    h, w = mag.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    rx = xs - (w - 1) / 2.0
    ry = ys - (h - 1) / 2.0
    rn = np.sqrt(rx * rx + ry * ry) + 1e-6
    radial = float(np.mean((u * rx + v * ry) / rn) / mean_mag)
    return diff, mean_mag, coherence, radial


def _motion_and_flow(
    cap: cv2.VideoCapture, scene: MediaUnit, fps: float, scfg: SamplingConfig,
    denoise: bool = False,
) -> tuple[float, float, float, float]:
    """返回单元内 (motion, flow_mag, flow_coherence, flow_radial) 均值。"""
    start = scene.start_time or 0.0
    duration = scene.duration or 0.0
    gap = min(scfg.motion_gap, max(duration / 4.0, 1.0 / fps))
    diffs: list[float] = []
    mags: list[float] = []
    cohs: list[float] = []
    rads: list[float] = []
    for frac in (0.3, 0.7):
        t = start + duration * frac
        f1 = _read_at(cap, t, fps, scene)
        f2 = _read_at(cap, t + gap, fps, scene)
        if f1 is None or f2 is None:
            continue
        d, mg, co, ra = _flow_features(f1, f2, scfg.downscale, denoise)
        diffs.append(d)
        mags.append(mg)
        cohs.append(co)
        rads.append(ra)
    if not diffs:
        return 0.0, 0.0, 0.0, 0.0
    return (
        float(np.mean(diffs)),
        float(np.mean(mags)),
        float(np.mean(cohs)),
        float(np.mean(rads)),
    )


def visual_features_from_frames(
    frames: list[np.ndarray], scfg: SamplingConfig
) -> UnitFeatures:
    """单帧/多帧的静态视觉特征(图片与视频共用; 不含运动/光流)。"""
    feat = UnitFeatures()
    if not frames:
        return feat

    small = [_resize(f, scfg.downscale) for f in frames]
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in small]

    feat.brightness = float(np.mean([g.mean() for g in grays]))
    hsvs = [cv2.cvtColor(f, cv2.COLOR_BGR2HSV) for f in small]
    feat.saturation = float(np.mean([h[:, :, 1].mean() for h in hsvs]))
    feat.is_bw = feat.saturation < scfg.bw_saturation
    feat.sharpness = float(np.mean([cv2.Laplacian(g, cv2.CV_64F).var() for g in grays]))
    feat.text_score = float(np.mean([_edge_ratio(g) for g in grays]))
    # 底部 1/3 边缘密度(字幕通常在画面下部)
    feat.lower_text_score = float(np.mean([_edge_ratio(g[int(g.shape[0] * 2 / 3):, :]) for g in grays]))
    # 颜色均值(BGR), 用于风景/色调判定
    bgr = [f.mean(axis=(0, 1)) for f in small]
    feat.mean_b = float(np.mean([m[0] for m in bgr]))
    feat.mean_g = float(np.mean([m[1] for m in bgr]))
    feat.mean_r = float(np.mean([m[2] for m in bgr]))
    return feat


def analyze_visual(
    cap: cv2.VideoCapture, scene: MediaUnit, fps: float, scfg: SamplingConfig,
    frames: Optional[list[np.ndarray]] = None,
) -> UnitFeatures:
    """对单个单元抽帧并计算视觉特征。

    ``frames`` 可由调用方预先用 :func:`sample_scene_frames` 采好并复用,
    避免每个场景重复 seek。
    """
    if frames is None:
        frames = _sample_frames(cap, scene, fps, scfg)
    feat = visual_features_from_frames(frames, scfg)
    if not frames:
        return feat

    # 运动量 + 光流(运镜): 用相隔 motion_gap 的帧对, 避免长场景里把"内容变化"误当"镜头运动"
    # 黑白片颗粒会让帧差虚高, 算帧差/光流前先高斯去噪(denoise)
    denoise = scfg.denoise and feat.is_bw
    feat.motion, feat.flow_mag, feat.flow_coherence, feat.flow_radial = _motion_and_flow(
        cap, scene, fps, scfg, denoise
    )
    return feat


class AudioTrack:
    """解码后音频的逐帧特征。"""

    def __init__(self, times: np.ndarray, rms: np.ndarray, zcr: np.ndarray):
        self.times = times  # 每帧中心时刻(秒)
        self.rms = rms      # 每帧能量
        self.zcr = zcr      # 每帧过零率


def decode_audio(path: str, acfg: AudioConfig) -> Optional[AudioTrack]:
    """用 ffmpeg 解码单声道音频并计算逐帧 RMS / 过零率。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        log.warning("未找到 ffmpeg, 跳过音频分析")
        return None
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-i", path, "-vn", "-ac", "1", "-ar", str(acfg.sample_rate),
        "-f", "f32le", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False)
    except FileNotFoundError:
        return None
    if proc.returncode != 0:
        return None
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    if raw.size == 0:
        return None

    sr = acfg.sample_rate
    win = max(1, int(acfg.window * sr))
    hop = max(1, int(acfg.hop * sr))
    if raw.size < win:
        return None

    n_frames = 1 + (raw.size - win) // hop
    times = np.empty(n_frames, dtype=np.float64)
    rms = np.empty(n_frames, dtype=np.float64)
    zcr = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = raw[i * hop : i * hop + win]
        rms[i] = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        zcr[i] = float(np.mean(np.abs(np.diff(np.sign(seg)))) / 2.0)
        times[i] = (i * hop + win / 2.0) / sr
    return AudioTrack(times, rms, zcr)


def scene_audio_features(
    track: AudioTrack, scene: MediaUnit, acfg: AudioConfig
) -> tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]:
    """聚合单元内的音频帧, 返回 (rms, zcr, speech, music, silence) 占比。"""
    if track is None:
        return None, None, None, None, None
    start = scene.start_time or 0.0
    end = scene.end_time if scene.end_time is not None else start
    mask = (track.times >= start) & (track.times < end)
    idx = np.where(mask)[0]
    if idx.size == 0:
        return None, None, None, None, None
    frms = track.rms[idx]
    fzcr = track.zcr[idx]
    rms = float(frms.mean())
    zcr = float(fzcr.mean())
    voiced = frms >= acfg.rms_silence
    speech = float(((voiced) & (fzcr > acfg.zcr_speech)).mean())
    music = float(((voiced) & (fzcr <= acfg.zcr_speech)).mean())
    silence = float((~voiced).mean())
    return rms, zcr, speech, music, silence
