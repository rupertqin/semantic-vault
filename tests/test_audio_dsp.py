"""音频 DSP 测试: 合成信号 -> 谱特征/BPM/静音/淡入淡出/波形。"""
import os
import shutil
import wave

import cv2
import numpy as np
import pytest

from semantic_vault import audio
from semantic_vault.config import AudioDspConfig, AudioSegmentConfig
from semantic_vault.models import AssetInfo

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="音频 DSP 需要系统 ffmpeg"
)

SR = 16000


def _write_wav(path, sig, sr=SR, channels=1):
    pcm = (np.clip(np.asarray(sig, dtype=np.float32), -1, 1) * 32767).astype("<i2")
    data = pcm.tobytes()
    if channels == 2:
        data = np.repeat(pcm, 2).tobytes()
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(channels)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(data)


def _tone(seconds, freq=440.0, amp=0.3, sr=SR):
    t = np.arange(int(sr * seconds)) / sr
    return amp * np.sin(2 * np.pi * freq * t)


def test_tone_spectral_features(tmp_path):
    path = tmp_path / "tone.wav"
    _write_wav(path, _tone(2.0))
    analysis = audio.analyze_file(str(path), AudioDspConfig())
    assert analysis is not None
    assert analysis.duration == pytest.approx(2.0, abs=0.1)
    feat = audio.features_for(analysis, 0.0, analysis.duration, AudioDspConfig())
    # 440Hz 纯音的谱质心应落在 400~520Hz
    assert 350 <= feat.spectral_centroid <= 550
    assert feat.silence_ratio == pytest.approx(0.0, abs=0.05)
    assert feat.loudness_db < 0
    # 纯音没有可用的起音, 不猜 BPM
    assert feat.bpm is None


def test_click_track_bpm(tmp_path):
    sr = SR
    seconds = 8.0
    x = np.zeros(int(sr * seconds), dtype=np.float32)
    rng = np.random.default_rng(0)
    burst = rng.normal(0, 0.4, int(sr * 0.02)).astype(np.float32)
    for i in range(int(seconds / 0.5)):          # 120 BPM
        start = int(i * 0.5 * sr)
        x[start:start + burst.size] += burst
    path = tmp_path / "click.wav"
    _write_wav(path, x)
    analysis = audio.analyze_file(str(path), AudioDspConfig())
    assert analysis is not None
    feat = audio.features_for(analysis, 0.0, analysis.duration, AudioDspConfig())
    assert feat.bpm is not None
    assert 100 <= feat.bpm <= 140


def _click_track(path, bpm, seconds=12.0):
    x = np.zeros(int(SR * seconds), dtype=np.float32)
    rng = np.random.default_rng(0)
    burst = rng.normal(0, 0.4, int(SR * 0.02)).astype(np.float32)
    step = 60.0 / bpm
    for i in range(int(seconds / step)):
        start = int(i * step * SR)
        x[start:start + burst.size] += burst
    _write_wav(path, x)
    return audio.analyze_file(str(path), AudioDspConfig())


def test_multichunk_frames_aligned(tmp_path):
    # 跨解码块的音频: 谱通量必须与帧序列等长, 否则 features_for 的布尔掩码会错位
    _click_track(tmp_path / "long.wav", 120.0, seconds=4.0)
    cfg = AudioDspConfig(chunk_seconds=0.5)   # 强制切成多块
    analysis = audio.analyze_file(str(tmp_path / "long.wav"), cfg)
    assert analysis is not None
    n = analysis.times.size
    assert n > 0
    assert analysis.flux.size == n
    assert analysis.rms.size == n
    feat = audio.features_for(analysis, 0.0, analysis.duration, cfg)
    assert feat.bpm is not None


def test_slow_tempo_not_doubled(tmp_path):
    # 60 BPM 的慢歌不能被「折算到常用速度区间」写成 120
    analysis = _click_track(tmp_path / "slow.wav", 60.0)
    assert analysis is not None
    feat = audio.features_for(analysis, 0.0, analysis.duration, AudioDspConfig())
    assert feat.bpm is not None
    assert 50 <= feat.bpm <= 70


def test_noise_has_no_bpm(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "noise.wav"
    _write_wav(path, rng.normal(0, 0.3, int(SR * 6)).astype(np.float32))
    analysis = audio.analyze_file(str(path), AudioDspConfig())
    assert analysis is not None
    feat = audio.features_for(analysis, 0.0, analysis.duration, AudioDspConfig())
    assert feat.bpm is None


def test_sustained_pad_has_no_bpm(tmp_path):
    seconds = 8.0
    t = np.arange(int(SR * seconds)) / SR
    pad = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 331 * t)
    path = tmp_path / "pad.wav"
    _write_wav(path, pad)
    analysis = audio.analyze_file(str(path), AudioDspConfig())
    assert analysis is not None
    feat = audio.features_for(analysis, 0.0, analysis.duration, AudioDspConfig())
    assert feat.bpm is None


def test_silence_ratio_and_segmentation(tmp_path):
    silence = np.zeros(int(SR * 1.2), dtype=np.float32)
    sig = np.concatenate([_tone(1.0), silence, _tone(1.0)])
    path = tmp_path / "three.wav"
    _write_wav(path, sig)
    before = path.read_bytes()

    analysis = audio.analyze_file(str(path), AudioDspConfig())
    feat = audio.features_for(analysis, 0.0, analysis.duration, AudioDspConfig())
    assert 0.2 <= feat.silence_ratio <= 0.5

    # 默认不切段: 整首一个单元
    assert audio.segment_ranges(analysis, AudioSegmentConfig()) == [
        (0.0, analysis.duration)
    ]
    # 开启静音切段 -> 两段
    cfg = AudioSegmentConfig(
        enabled=True, min_duration=0.3, min_silence_duration=0.5,
        silence_threshold_db=-35.0,
    )
    segs = audio.segment_ranges(analysis, cfg)
    assert len(segs) == 2
    assert segs[0][0] == 0.0
    assert 0.8 < segs[1][0] < 2.2    # 切在静音区间中间
    assert segs[1][1] == pytest.approx(analysis.duration, abs=0.1)

    # 切段只是派生数据: 源文件字节不变
    assert path.read_bytes() == before


def test_fade_in_out(tmp_path):
    seconds = 2.0
    t = np.arange(int(SR * seconds)) / SR
    env = np.minimum(1.0, t / 0.5) * np.minimum(1.0, (seconds - t) / 0.5)
    path = tmp_path / "fade.wav"
    _write_wav(path, _tone(seconds) * env)
    analysis = audio.analyze_file(str(path), AudioDspConfig())
    feat = audio.features_for(analysis, 0.0, analysis.duration, AudioDspConfig())
    assert feat.fade_in is not None and 0.05 <= feat.fade_in <= 0.7
    assert feat.fade_out is not None and 0.05 <= feat.fade_out <= 0.7


def test_waveform_png(tmp_path):
    path = tmp_path / "w.wav"
    _write_wav(path, _tone(1.0))
    dst = tmp_path / "wave.jpg"
    assert audio.waveform_thumbnail(str(path), str(dst), width=160, height=64)
    img = cv2.imread(str(dst))
    assert img is not None
    assert img.shape[:2] == (64, 160)
    assert img.max() > 20          # 画上了波形


def test_describe_has_measurements_only(tmp_path):
    path = tmp_path / "t.wav"
    _write_wav(path, _tone(1.5), channels=2)
    analysis = audio.analyze_file(str(path), AudioDspConfig())
    feat = audio.features_for(analysis, 0.0, analysis.duration, AudioDspConfig())
    info = AssetInfo(path=str(path), name="t.wav", kind="audio", sample_rate=SR, channels=2)
    text = audio.describe(feat, 1.5, info)
    assert "时长 1.5s" in text
    assert "dBFS" in text
    assert "2声道" in text
    # 不出现语义判断
    for word in ("温馨", "紧张", "风格"):
        assert word not in text


def test_analyze_file_without_ffmpeg(monkeypatch, tmp_path):
    import semantic_vault.audio as audiomod

    monkeypatch.setattr(audiomod.shutil, "which", lambda name: None)
    assert audiomod.analyze_file("whatever.wav", AudioDspConfig()) is None
