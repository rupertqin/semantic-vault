"""音频 DSP: 流式解码 + 纯 numpy 特征(BPM/谱特征/静音/淡入淡出) + 静音切段。

设计边界(见 docs/adr/0002):

- 这里**只产出可测量的 Technical Features**, 不产生语义标签;
- 语义标签由 :mod:`semantic_vault.clap`(零样本)或人工标注写入;
- 切段只是派生数据(起止时间), 源文件永不物理切割。

不依赖 librosa: STFT 用 ``numpy.fft.rfft`` + 滑窗向量化, 音频按块解码控制内存。
"""
from __future__ import annotations

import logging
import math
import shutil
import subprocess
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

from .config import AudioDspConfig, AudioSegmentConfig
from .models import AssetInfo, UnitFeatures

log = logging.getLogger(__name__)

_EPS = 1e-10
# 波形缩略图只需包络, 2kHz 足够(且长音频也不至于吃内存)
_WAVE_RATE = 2000
_WAVE_MAX_SECONDS = 3 * 3600


def _ffmpeg() -> Optional[str]:
    return shutil.which("ffmpeg")


def iter_pcm(
    path: str, sample_rate: int, chunk_seconds: float = 60.0, start: float = 0.0,
    duration: Optional[float] = None,
) -> Iterator[np.ndarray]:
    """用 ffmpeg 把音频解成单声道 float32, 按块产出(控制内存峰值)。"""
    exe = _ffmpeg()
    if not exe:
        log.warning("未找到 ffmpeg, 跳过音频分析")
        return
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-nostdin"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", path, "-vn"]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-ac", "1", "-ar", str(int(sample_rate)), "-f", "f32le", "-"]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    block = max(1, int(chunk_seconds * sample_rate)) * 4
    try:
        if proc.stdout is None:  # 理论上不会发生(stdout=PIPE), 兜底避免 -O 下静默失效
            return
        while True:
            raw = proc.stdout.read(block)
            if not raw:
                break
            yield np.frombuffer(raw, dtype=np.float32)
    finally:
        if proc.stdout:
            try:
                proc.stdout.close()
            except OSError:
                pass
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:  # pragma: no cover - 进程已退出
            try:
                proc.kill()
            except Exception:
                pass


def decode_pcm_array(
    path: str, sample_rate: int, max_seconds: Optional[float] = None,
    start: float = 0.0,
) -> Optional[np.ndarray]:
    """把(某段/前 N 秒)音频解成一条 float32 数组(CLAP 编码用)。"""
    chunks = list(
        iter_pcm(path, sample_rate, chunk_seconds=30.0, start=start, duration=max_seconds)
    )
    if not chunks:
        return None
    return np.concatenate(chunks)


@dataclass
class AudioAnalysis:
    """逐帧特征(一次解码算好, 多个切段复用)。"""

    duration: float
    sample_rate: int
    times: np.ndarray           # 帧中心时刻(秒)
    rms: np.ndarray
    peak_frames: np.ndarray
    zcr: np.ndarray
    centroid: np.ndarray
    flatness: np.ndarray
    rolloff: np.ndarray
    flux: np.ndarray

    @property
    def frame_rate(self) -> float:
        return 1.0 / float(np.median(np.diff(self.times))) if self.times.size > 1 else 0.0

    @property
    def rms_db(self) -> np.ndarray:
        return 20.0 * np.log10(np.maximum(self.rms, _EPS))


def analyze_file(path: str, cfg: AudioDspConfig) -> Optional[AudioAnalysis]:
    """流式解码并计算逐帧特征; ffmpeg 不可用或音频为空时返回 None。"""
    sr = int(cfg.sample_rate)
    n_fft = max(64, int(cfg.n_fft))
    hop = max(1, int(cfg.hop))
    window = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr).astype(np.float32)

    carry = np.zeros(0, dtype=np.float32)
    carry_start = 0          # carry 第一个样本的全局下标
    prev_mag: Optional[np.ndarray] = None
    total = 0

    buf_rms: list[np.ndarray] = []
    buf_peak: list[np.ndarray] = []
    buf_zcr: list[np.ndarray] = []
    buf_centroid: list[np.ndarray] = []
    buf_flat: list[np.ndarray] = []
    buf_roll: list[np.ndarray] = []
    buf_flux: list[np.ndarray] = []
    buf_times: list[np.ndarray] = []

    for chunk in iter_pcm(path, sr, cfg.chunk_seconds):
        total += int(chunk.size)
        buf = np.concatenate([carry, chunk]) if carry.size else chunk
        if buf.size < n_fft:
            carry, carry_start = buf, carry_start
            continue
        n = 1 + (buf.size - n_fft) // hop
        frames = np.lib.stride_tricks.sliding_window_view(buf, n_fft)[::hop][:n]
        mag = np.abs(np.fft.rfft(frames * window, axis=1)).astype(np.float32)
        denom = mag.sum(axis=1) + _EPS

        buf_rms.append(np.sqrt(np.mean(frames * frames, axis=1)))
        buf_peak.append(np.max(np.abs(frames), axis=1))
        signs = np.signbit(frames)
        buf_zcr.append(np.mean(signs[:, 1:] != signs[:, :-1], axis=1))
        buf_centroid.append((mag * freqs).sum(axis=1) / denom)
        buf_flat.append(
            np.exp(np.mean(np.log(mag + _EPS), axis=1)) / (np.mean(mag, axis=1) + _EPS)
        )
        cum = np.cumsum(mag, axis=1)
        roll_idx = np.argmax(cum >= 0.85 * denom[:, None], axis=1)
        buf_roll.append(freqs[roll_idx])

        with_prev = np.vstack([prev_mag, mag]) if prev_mag is not None else mag
        flux = np.maximum(np.diff(with_prev, axis=0), 0.0).sum(axis=1)
        if prev_mag is None:
            # 首块的第一个帧没有前一帧, 补 0 后长度才与帧数一致
            flux = np.concatenate([[0.0], flux])
        if flux.size < n:  # 兜底: 任何情况下都要与 times 等长
            flux = np.concatenate([np.zeros(n - flux.size), flux])
        elif flux.size > n:
            flux = flux[:n]
        buf_flux.append(flux.astype(np.float64))
        prev_mag = mag[-1]

        starts = carry_start + np.arange(n) * hop
        buf_times.append((starts + n_fft / 2.0) / sr)

        carry = buf[n * hop:]
        carry_start += n * hop

    if not buf_rms:
        return None

    times = np.concatenate(buf_times)
    rms = np.concatenate(buf_rms)
    duration = max(float(total) / sr, float(times[-1]) if times.size else 0.0)
    return AudioAnalysis(
        duration=duration,
        sample_rate=sr,
        times=times,
        rms=rms,
        peak_frames=np.concatenate(buf_peak),
        zcr=np.concatenate(buf_zcr),
        centroid=np.concatenate(buf_centroid),
        flatness=np.concatenate(buf_flat),
        rolloff=np.concatenate(buf_roll),
        flux=np.concatenate(buf_flux),
    )


def _onset_envelope(analysis: AudioAnalysis) -> np.ndarray:
    """谱通量去局部均值并归零(近似 librosa.onset.onset_strength)。"""
    env = analysis.flux.astype(np.float64)
    if env.size == 0:
        return env
    win = max(1, min(8, env.size))
    kernel = np.ones(win, dtype=np.float64) / win
    local = np.convolve(env, kernel, mode="same")
    env = np.maximum(env - local, 0.0)
    peak = float(np.percentile(env, 95)) if env.size else 0.0
    return env / (peak + _EPS)


def _estimate_bpm(
    analysis: AudioAnalysis, env: np.ndarray, cfg: AudioDspConfig
) -> tuple[Optional[float], float]:
    """自相关估 BPM(40~200) + 节拍强度; 返回 (bpm, strength)。

    起音太少(纯音/持续环境声)时自相关没有意义, 直接返回 None —— 不猜。
    自相关在半速/倍速处常有同等高的峰(节拍本身是周期性的, 这是固有歧义),
    用对数正态先验挑更常见的那个速度; 先验只做倍频取舍, 不改测量周期。
    """
    frame_rate = analysis.frame_rate
    if frame_rate <= 0 or env.size < 16:
        return None, 0.0
    onset_rate = _onset_rate(env, frame_rate)
    if onset_rate is None or onset_rate * (env.size / frame_rate) < 4:
        return None, 0.0
    # 大部分帧都停在高位 = 持续音/铺底氛围, 自相关峰只是包络的缓慢波动(不猜 BPM)
    peak = float(env.max()) if env.size else 0.0
    if peak <= _EPS:
        return None, 0.0
    active = float((env > 0.2 * peak).mean())
    sustained = float((env > 0.5 * peak).mean())
    if active > 0.35 or sustained > 0.15:
        return None, 0.0
    x = env - env.mean()
    ac = np.correlate(x, x, mode="full")[x.size - 1:]
    if ac.size < 3 or ac[0] <= _EPS:
        return None, 0.0
    ac = ac / ac[0]
    lo = int(max(1, round(frame_rate * 60.0 / 200.0)))
    hi = int(min(ac.size - 2, round(frame_rate * 60.0 / 40.0)))
    if hi <= lo:
        return None, 0.0
    band = ac[lo:hi]
    # 只在真正的局部峰上挑(帧长量化会让真实周期的峰落在两个整数 lag 之间,
    # 直接 argmax 会偏向恰好落在整数 lag 的倍频), 再用抛物线细化到亚帧精度。
    floor = float(np.mean(band))
    sigma = max(float(cfg.tempo_prior_octaves), 1e-6)
    prior_bpm = max(float(cfg.tempo_prior_bpm), 1e-6)
    best: Optional[tuple[float, float, float]] = None   # (weighted, bpm, 原始峰值)
    strongest = 0.0
    for k in range(1, band.size - 1):
        if not (band[k] >= band[k - 1] and band[k] >= band[k + 1]):
            continue
        peak = float(np.clip(band[k], 0.0, 1.0))
        strongest = max(strongest, peak)
        # 峰值必须明显高于整个速度区间的地板, 否则就是噪音(纯音/持续环境声)的波动
        if peak - floor < 0.25:
            continue
        lag = lo + k
        a, b, c = ac[lag - 1], ac[lag], ac[lag + 1]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if abs(denom) > _EPS else 0.0
        period = lag + shift
        if period <= 0:
            continue
        bpm = 60.0 * frame_rate / period
        weight = math.exp(-0.5 * (math.log2(bpm / prior_bpm) / sigma) ** 2)
        weighted = peak * weight
        if best is None or weighted > best[0]:
            best = (weighted, bpm, peak)
    if best is None:
        return None, strongest
    return best[1], best[2]


def _onset_rate(env: np.ndarray, frame_rate: float) -> Optional[float]:
    """每秒起音数(局部峰 + 高于均值)。"""
    if env.size < 3 or frame_rate <= 0:
        return None
    thresh = env.mean() + env.std()
    peaks = (env[1:-1] > env[:-2]) & (env[1:-1] >= env[2:]) & (env[1:-1] > thresh)
    return float(peaks.sum()) / (env.size / frame_rate)


def features_for(
    analysis: AudioAnalysis, start: Optional[float], end: Optional[float],
    cfg: AudioDspConfig,
) -> UnitFeatures:
    """聚合某时间范围内的 DSP 特征。"""
    feat = UnitFeatures()
    lo = 0.0 if start is None else float(start)
    hi = analysis.duration if end is None else float(end)
    mask = (analysis.times >= lo) & (analysis.times < hi)
    if not mask.any():
        # 段落在解码帧范围之外(理论不会发生); 兜底用整首, 但要留痕
        log.warning("单元时间范围 %.2fs~%.2fs 内没有帧, 用整段特征兜底", lo, hi)
        mask = np.ones_like(analysis.times, dtype=bool)

    rms = analysis.rms[mask]
    rms_db = 20.0 * np.log10(np.maximum(rms, _EPS))
    feat.rms = float(rms.mean())
    feat.zcr = float(analysis.zcr[mask].mean())
    feat.silence_ratio = float((rms_db < cfg.silence_db).mean())
    feat.loudness_db = float(20.0 * math.log10(max(float(rms.mean()), _EPS)))
    feat.peak_db = float(20.0 * math.log10(max(float(analysis.peak_frames[mask].max()), _EPS)))
    feat.spectral_centroid = float(analysis.centroid[mask].mean())
    feat.spectral_flatness = float(analysis.flatness[mask].mean())
    feat.spectral_rolloff = float(analysis.rolloff[mask].mean())

    env = _onset_envelope(analysis)
    if env.size != analysis.times.size:
        # 起音包络与帧序列必须等长才能共用 mask; 理论上不会走到这里
        log.warning("起音包络长度 %d 与帧数 %d 不一致, 已对齐", env.size, analysis.times.size)
        if env.size > analysis.times.size:
            env = env[: analysis.times.size]
        else:
            env = np.concatenate([np.zeros(analysis.times.size - env.size), env])
    local_env = env[mask]
    frame_rate = analysis.frame_rate
    feat.bpm, strength = _estimate_bpm(analysis, local_env, cfg)
    feat.onset_rate = _onset_rate(local_env, frame_rate)

    # 淡入/淡出: 从静音爬到 90 分位一半电平所需时间(超过窗口则视为没有淡入淡出)
    level = float(np.percentile(rms, 90)) if rms.size else 0.0
    if level > _EPS:
        above = np.where(rms >= level * 0.5)[0]
        if above.size:
            times = analysis.times[mask]
            t_in = float(times[above[0]] - lo)
            t_out = float(hi - times[above[-1]])
            if 0.0 <= t_in <= cfg.fade_seconds:
                feat.fade_in = round(t_in, 3)
            if 0.0 <= t_out <= cfg.fade_seconds:
                feat.fade_out = round(t_out, 3)

    feat.extra = {
        "beat_strength": round(strength, 4),
        "crest": round(feat.peak_db - feat.loudness_db, 3) if feat.peak_db is not None else None,
        "rolloff85": round(feat.spectral_rolloff, 1) if feat.spectral_rolloff is not None else None,
        # 响度分布: 平均值容易被瞬时峰值拉高, 中位数/95 分位更能代表实际听感
        "dbfs_median": round(float(np.median(rms_db)), 2) if rms_db.size else None,
        "dbfs_p95": round(float(np.percentile(rms_db, 95)), 2) if rms_db.size else None,
    }
    return feat


def segment_ranges(
    analysis: AudioAnalysis, cfg: AudioSegmentConfig
) -> list[tuple[float, float]]:
    """按静音切段; ``enabled=False`` 时整首一段。段是派生数据, 不切源文件。"""
    duration = float(analysis.duration)
    if duration <= 0:
        return [(0.0, 0.0)]
    if not cfg.enabled:
        return [(0.0, duration)]

    rms_db = analysis.rms_db
    if rms_db.size == 0:
        return [(0.0, duration)]
    p95 = float(np.percentile(rms_db, 95))
    thr = max(float(cfg.silence_threshold_db), p95 - 40.0)
    silent = rms_db < thr

    frame_rate = analysis.frame_rate or 1.0
    step = 1.0 / frame_rate
    cuts: list[float] = []
    i = 0
    while i < silent.size:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < silent.size and silent[j]:
            j += 1
        run = (j - i) * step
        if run >= cfg.min_silence_duration:
            cuts.append(float(analysis.times[(i + j - 1) // 2]))
        i = j

    bounds = [0.0] + [c for c in cuts if 0.0 < c < duration] + [duration]
    segments: list[tuple[float, float]] = []
    for a, b in zip(bounds, bounds[1:]):
        if b - a <= 1e-3:
            continue
        if segments and b - a < cfg.min_duration:
            segments[-1] = (segments[-1][0], b)   # 太短并入前一段
        else:
            segments.append((a, b))
    if not segments:
        return [(0.0, duration)]

    # 超过上限时合并最短的相邻段, 保留静音边界(不改成等分, 免得把语义边界切坏)
    while len(segments) > cfg.max_units:
        shortest = min(
            range(len(segments)),
            key=lambda i: segments[i][1] - segments[i][0],
        )
        if shortest == 0:
            pair = 0
        elif shortest == len(segments) - 1:
            pair = shortest - 1
        else:
            left = segments[shortest][0] - segments[shortest - 1][0]
            right = segments[shortest + 1][1] - segments[shortest][1]
            pair = shortest - 1 if left <= right else shortest
        segments[pair] = (segments[pair][0], segments[pair + 1][1])
        del segments[pair + 1]
    return segments


def describe(feat: UnitFeatures, duration: float, asset: AssetInfo) -> str:
    """事实性描述(只陈述测量值, 不做语义判断)。"""
    parts = [f"时长 {duration:.1f}s"]
    if asset.sample_rate:
        parts.append(f"{asset.sample_rate / 1000:.1f}kHz")
    if asset.channels:
        parts.append(f"{asset.channels}声道")
    if feat.loudness_db is not None:
        parts.append(f"响度 {feat.loudness_db:.1f} dBFS")
    if feat.peak_db is not None:
        parts.append(f"峰值 {feat.peak_db:.1f} dBFS")
    if feat.bpm:
        parts.append(f"BPM {feat.bpm:.0f}")
    if feat.silence_ratio is not None:
        parts.append(f"静音 {feat.silence_ratio * 100:.0f}%")
    if feat.fade_in:
        parts.append(f"淡入 {feat.fade_in:.1f}s")
    if feat.fade_out:
        parts.append(f"淡出 {feat.fade_out:.1f}s")
    if feat.spectral_centroid is not None:
        parts.append(f"谱质心 {feat.spectral_centroid:.0f}Hz")
    return " / ".join(parts)


def waveform_thumbnail(
    path: str,
    dst: str,
    start: Optional[float] = None,
    end: Optional[float] = None,
    width: int = 320,
    height: int = 128,
) -> bool:
    """把音频(片段)的波形画成 PNG 缩略图; 失败返回 False。"""
    import cv2

    lo = max(0.0, float(start or 0.0))
    dur = None
    if end is not None:
        dur = max(0.0, float(end) - lo)
        dur = min(dur, _WAVE_MAX_SECONDS)
    else:
        dur = _WAVE_MAX_SECONDS
    chunks = list(iter_pcm(path, _WAVE_RATE, chunk_seconds=60.0, start=lo, duration=dur))
    if not chunks:
        return False
    x = np.concatenate(chunks)
    if x.size == 0:
        return False

    w = max(16, int(width))
    h = max(32, int(height))
    n = x.size
    edges = np.linspace(0, n, w + 1).astype(np.int64)[:-1]
    mins = np.minimum.reduceat(x, edges)
    maxs = np.maximum.reduceat(x, edges)
    peak = max(float(np.abs(x).max()), _EPS)
    mins = mins / peak
    maxs = maxs / peak

    canvas = np.full((h, w, 3), 17, dtype=np.uint8)   # 深色底, 与素材页一致
    mid = h / 2.0
    cv2.line(canvas, (0, int(mid)), (w - 1, int(mid)), (38, 43, 54), 1)
    color = (255, 141, 76)  # BGR
    for i in range(w):
        y0 = int(mid - maxs[i] * (h / 2.0 - 2))
        y1 = int(mid - mins[i] * (h / 2.0 - 2))
        cv2.line(canvas, (i, y0), (i, y1), color, 1)
    if dst.lower().endswith((".jpg", ".jpeg")):
        return bool(cv2.imwrite(dst, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85]))
    return bool(cv2.imwrite(dst, canvas))   # PNG 不接受 JPEG 参数
