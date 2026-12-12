import numpy as np
import pytest

from semantic_vault import features
from semantic_vault.config import SamplingConfig
from semantic_vault.features import _frame_diff_mean, is_grayscale
from semantic_vault.models import MediaUnit


def _gray(w=64, h=64, val=128):
    return np.full((h, w, 3), val, dtype=np.uint8)


def test_is_grayscale_gray_frame():
    assert is_grayscale(_gray()) is True


def test_is_grayscale_color_frame():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :, 2] = 255  # BGR: R=255 -> 高饱和红色
    assert is_grayscale(img) is False


def test_frame_diff_denoise_reduces_grain():
    # 两帧独立噪声: 去噪后帧差应显著减小(颗粒被高斯平滑掉)
    rng = np.random.default_rng(0)
    f1 = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    f2 = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    raw = _frame_diff_mean(f1, f2, downscale=640, denoise=False)
    denoised = _frame_diff_mean(f1, f2, downscale=640, denoise=True)
    assert denoised < raw


class _FakeCap:
    """最小 VideoCapture 替身: 只支持 set/read, 帧号即下标。"""

    def __init__(self, frames):
        self._frames = frames
        self._pos = 0

    def set(self, prop, value):
        self._pos = int(value)

    def read(self):
        return True, self._frames[min(self._pos, len(self._frames) - 1)]


def test_sample_scene_frames_returns_times_and_includes_midpoint():
    cap = _FakeCap([_gray()] * 10)
    scene = MediaUnit(index=0, start_time=0.0, end_time=10.0)
    samples = features.sample_scene_frames(cap, scene, 1.0, SamplingConfig(max_frames=6))
    assert len(samples) == 6
    times = [round(t, 1) for t, _ in samples]
    assert 5.0 in times          # 中点被强制纳入, caption 可直接复用
    assert times[0] == 0.0 and times[-1] == 10.0


def test_analyze_visual_uses_provided_frames(monkeypatch):
    def _no_sample(*args, **kwargs):
        raise AssertionError("传入 frames 后不应再抽帧")

    monkeypatch.setattr(features, "_sample_frames", _no_sample)
    monkeypatch.setattr(features, "_motion_and_flow", lambda *a, **k: (0.0, 0.0, 0.0, 0.0))

    frame = _gray(val=200)
    scene = MediaUnit(index=0, start_time=0.0, end_time=1.0)
    feat = features.analyze_visual(
        None, scene, 24.0, SamplingConfig(), frames=[frame]
    )
    assert feat.brightness == pytest.approx(200.0, abs=1.0)
    assert feat.saturation == pytest.approx(0.0, abs=0.5)

