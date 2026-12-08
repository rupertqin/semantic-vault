from semantic_video.config import TagConfig
from semantic_video.models import UnitFeatures
from semantic_video.tags import (
    _camera_move,
    _lighting,
    _motion_tag,
    _tone,
    derive_tags,
)


def _feat(**kw):
    f = UnitFeatures()
    for k, v in kw.items():
        setattr(f, k, v)
    return f


# ---- 字幕 ----
def test_subtitle_on():
    f = _feat(lower_text_score=0.1)
    assert "有字幕" in derive_tags(f, TagConfig())


def test_subtitle_off():
    f = _feat(lower_text_score=0.0)
    assert "无字幕" in derive_tags(f, TagConfig())


def test_subtitle_prefers_screen_verdict():
    """有 OCR 行框判定时以它为准：底部纹理边缘密度高也不能判成有字幕。"""
    textured = _feat(lower_text_score=0.12)
    tags = derive_tags(textured, TagConfig(), has_subtitle=False)
    assert "无字幕" in tags and "有字幕" not in tags

    flat = _feat(lower_text_score=0.0)
    tags = derive_tags(flat, TagConfig(), has_subtitle=True)
    assert "有字幕" in tags and "无字幕" not in tags


# ---- 光线 ----
def test_lighting_bright():
    assert _lighting(_feat(brightness=180.0), TagConfig()) == "明亮"


def test_lighting_night():
    assert _lighting(_feat(brightness=30.0), TagConfig()) == "夜晚"


def test_lighting_dusk():
    f = _feat(brightness=100.0, mean_r=150.0, mean_b=120.0)
    assert _lighting(f, TagConfig()) == "黄昏"


def test_lighting_none():
    f = _feat(brightness=100.0, mean_r=130.0, mean_b=130.0)
    assert _lighting(f, TagConfig()) is None


# ---- 色调 ----
def test_tone_warm():
    f = _feat(mean_r=150.0, mean_b=120.0)
    assert _tone(f, TagConfig()) == "暖调"


def test_tone_cool():
    f = _feat(mean_r=120.0, mean_b=150.0)
    assert _tone(f, TagConfig()) == "冷调"


def test_tone_neutral():
    f = _feat(mean_r=130.0, mean_b=130.0)
    assert _tone(f, TagConfig()) is None


# ---- 运镜 ----
def test_camera_fixed():
    assert _camera_move(_feat(flow_mag=0.5), TagConfig()) == "固定"


def test_camera_zoom_in():
    assert _camera_move(_feat(flow_mag=5.0, flow_radial=0.5), TagConfig()) == "推"


def test_camera_zoom_out():
    assert _camera_move(_feat(flow_mag=5.0, flow_radial=-0.5), TagConfig()) == "拉"


def test_camera_pan():
    f = _feat(flow_mag=5.0, flow_radial=0.1, flow_coherence=0.8)
    assert _camera_move(f, TagConfig()) == "摇移"


def test_camera_handheld():
    f = _feat(flow_mag=5.0, flow_radial=0.1, flow_coherence=0.2)
    assert _camera_move(f, TagConfig()) == "手持"


# ---- 动态 ----
def test_motion():
    f = _feat(motion=5.0, is_bw=False)
    assert _motion_tag(f, TagConfig()) == "运动"


def test_still():
    f = _feat(motion=0.1, is_bw=False)
    assert _motion_tag(f, TagConfig()) == "静止"


def test_bw_higher_action_threshold():
    # 黑白片: 3.0 运动不再判"运动"(bw_action=4.0)
    f = _feat(motion=3.0, is_bw=True)
    assert _motion_tag(f, TagConfig()) == "静止"


def test_derive_tags_has_classical_dims_only():
    f = _feat(lower_text_score=0.1, brightness=180.0, mean_r=150.0, mean_b=120.0,
              flow_mag=5.0, flow_radial=0.1, flow_coherence=0.8, motion=0.1)
    tags = derive_tags(f, TagConfig())
    assert "有字幕" in tags
    assert "明亮" in tags
    assert "暖调" in tags
    assert "摇移" in tags
    assert "静止" in tags
    # 语义维度(景别/内容/情绪)不应由经典 CV 生成
    assert "空镜" not in tags and "静物" not in tags


# ---- 文字量(直接用 screen.py 的 text_level, 标签层不重算阈值) ----
def test_text_volume_no_fact_no_tag():
    """没判过文字量(OCR 关闭/不可用)时不产标签, 不按 text_score 猜。"""
    tags = derive_tags(_feat(text_score=0.5), TagConfig())
    assert not ({"无字", "少量字", "满屏文字"} & set(tags))


def test_text_volume_maps_text_level():
    assert "无字" in derive_tags(_feat(), TagConfig(), text_level="none")
    assert "少量字" in derive_tags(_feat(), TagConfig(), text_level="sparse")
    assert "满屏文字" in derive_tags(_feat(), TagConfig(), text_level="dense")
    # 未知/空值不产标签
    assert not ({"无字", "少量字", "满屏文字"} & set(derive_tags(_feat(), TagConfig(), text_level="?")))
