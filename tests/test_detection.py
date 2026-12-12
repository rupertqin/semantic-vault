from semantic_vault.config import DetectionConfig
from semantic_vault.detection import (
    _build_detector,
    _video_duration_seconds,
    merge_short_scenes,
)
from semantic_vault.models import MediaUnit


class _FakeVideo:
    def __init__(self, seconds=None, frames=None, fps=None):
        self._seconds = seconds
        self._frames = frames
        self._fps = fps

    @property
    def duration(self):
        class _T:
            def get_seconds(self):
                return self._s

        t = _T()
        t._s = self._seconds
        return t


def test_video_duration_fallback():
    assert _video_duration_seconds(_FakeVideo(seconds=9.0)) == 9.0


def _sc(i, s, e):
    return MediaUnit(index=i, start_time=s, end_time=e)


def test_merge_short_into_previous():
    scenes = [_sc(0, 0, 5), _sc(1, 5, 5.2), _sc(2, 5.2, 10)]
    out = merge_short_scenes(scenes, 0.5)
    assert len(out) == 2
    assert out[0].start_time == 0 and out[0].end_time == 5.2
    assert out[1].start_time == 5.2 and out[1].end_time == 10
    assert [s.index for s in out] == [0, 1]


def test_no_merge_when_all_long():
    out = merge_short_scenes([_sc(0, 0, 5), _sc(1, 5, 10)], 0.5)
    assert len(out) == 2


def test_single_short_kept():
    out = merge_short_scenes([_sc(0, 0, 0.1)], 0.5)
    assert len(out) == 1
    assert out[0].start_time == 0


def test_empty():
    assert merge_short_scenes([], 0.5) == []


def test_build_detector_adaptive_defaults():
    det = _build_detector(DetectionConfig())
    assert det.adaptive_threshold == 3.0
    assert det.min_content_val == 15.0
    assert det._weights.delta_hue == 1.0  # 默认不忽略色相


def test_build_detector_bw_knobs():
    cfg = DetectionConfig(method="adaptive", threshold=2.0, luma_only=True,
                          min_content_val=5.0, window_width=1)
    det = _build_detector(cfg)
    assert det.adaptive_threshold == 2.0
    assert det.min_content_val == 5.0
    assert det.window_width == 1
    # luma_only -> 忽略 hue/sat 分量, 只比亮度
    assert det._weights.delta_hue == 0.0
    assert det._weights.delta_sat == 0.0
    assert det._weights.delta_lum == 1.0


def test_build_detector_threshold_method_no_luma():
    # ThresholdDetector 不支持 luma_only/min_content_val, 不应报错
    det = _build_detector(DetectionConfig(method="threshold", luma_only=True, min_content_val=5.0))
    assert det.__class__.__name__ == "ThresholdDetector"
