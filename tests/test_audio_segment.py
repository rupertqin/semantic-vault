"""音频切段测试: 静音边界切段、段数与上限、源文件字节不变。"""
import shutil
import wave

import numpy as np
import pytest

from semantic_vault import audio
from semantic_vault.config import AudioDspConfig, AudioSegmentConfig

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="音频切段需要系统 ffmpeg"
)

SR = 16000


def _write_wav(path, sig, sr=SR):
    pcm = (np.clip(np.asarray(sig, dtype=np.float32), -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(pcm.tobytes())


def _tone(seconds, freq=440.0, amp=0.3, sr=SR):
    t = np.arange(int(sr * seconds)) / sr
    return amp * np.sin(2 * np.pi * freq * t)


def _bursts(count, tone_seconds=0.8, gap_seconds=0.8):
    """count 段波形, 段间用等长静音隔开。"""
    silence = np.zeros(int(SR * gap_seconds), dtype=np.float32)
    parts = []
    for i in range(count):
        if i:
            parts.append(silence)
        parts.append(_tone(tone_seconds))
    return np.concatenate(parts)


def _segment_cfg(**kwargs):
    base = dict(
        enabled=True, min_duration=0.3, min_silence_duration=0.4,
        silence_threshold_db=-35.0, max_units=200,
    )
    base.update(kwargs)
    return AudioSegmentConfig(**base)


def test_silence_splits_three_bursts(tmp_path):
    path = tmp_path / "three_bursts.wav"
    _write_wav(path, _bursts(3))
    before = path.read_bytes()

    analysis = audio.analyze_file(str(path), AudioDspConfig())
    assert analysis is not None
    segs = audio.segment_ranges(analysis, _segment_cfg())

    assert len(segs) == 3
    assert segs[0][0] == 0.0
    assert segs[-1][1] == pytest.approx(analysis.duration, abs=0.1)
    # 段内无静音、段间落在静音里: 段边界必须单调且切点位于静音区间
    for (a, b), (c, _) in zip(segs, segs[1:]):
        assert b <= c
        assert c - b < 0.05          # 相邻段首尾相接(静音属于两侧之一)

    # 切段是派生数据: 源文件字节不变
    assert path.read_bytes() == before


def test_segmentation_disabled_is_single_unit(tmp_path):
    path = tmp_path / "single.wav"
    _write_wav(path, _bursts(2))
    analysis = audio.analyze_file(str(path), AudioDspConfig())
    assert analysis is not None

    segs = audio.segment_ranges(analysis, AudioSegmentConfig())
    assert segs == [(0.0, analysis.duration)]


def test_max_units_merges_shortest(tmp_path):
    path = tmp_path / "many.wav"
    _write_wav(path, _bursts(6))
    analysis = audio.analyze_file(str(path), AudioDspConfig())
    assert analysis is not None

    cfg = _segment_cfg(max_units=3)
    segs = audio.segment_ranges(analysis, cfg)
    assert len(segs) == 3
    # 合并只动边界, 仍覆盖整首且不重叠
    assert segs[0][0] == 0.0
    assert segs[-1][1] == pytest.approx(analysis.duration, abs=0.1)
    for (_, b), (c, _) in zip(segs, segs[1:]):
        assert b == pytest.approx(c, abs=1e-6)


def test_short_segments_merge_into_previous(tmp_path):
    path = tmp_path / "short.wav"
    _write_wav(path, _bursts(3))
    analysis = audio.analyze_file(str(path), AudioDspConfig())
    assert analysis is not None

    # 段最短时长设得比单段还长 -> 全部并入前一段, 退化成整首
    segs = audio.segment_ranges(analysis, _segment_cfg(min_duration=5.0))
    assert len(segs) == 1
    assert segs[0] == pytest.approx((0.0, analysis.duration), abs=0.1)
