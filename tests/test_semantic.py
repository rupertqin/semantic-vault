from semantic_vault.config import SemanticConfig
from semantic_vault.models import MediaUnit, UnitFeatures
from semantic_vault.semantic import classify


def _feat(**kw):
    f = UnitFeatures()
    for k, v in kw.items():
        setattr(f, k, v)
    return f


def test_static_talking_head_speech():
    sc = MediaUnit(index=0, start_time=0.0, end_time=5.0)
    f = _feat(motion=0.2, face_ratio=0.8, text_score=0.01,
              speech_ratio=0.7, music_ratio=0.05, silence_ratio=0.2)
    tags = classify(sc, f, SemanticConfig())
    assert tags.shot_type == "static"
    assert tags.content == "talking_head"
    assert tags.audio == "speech"
    assert tags.pace == "slow"
    assert tags.suggested_use == "口播/访谈片段"


def test_dynamic_broll_music():
    sc = MediaUnit(index=1, start_time=5.0, end_time=5.5)
    f = _feat(motion=5.0, face_ratio=0.0, text_score=0.0,
              speech_ratio=0.0, music_ratio=0.9, silence_ratio=0.05)
    tags = classify(sc, f, SemanticConfig())
    assert tags.shot_type == "dynamic"
    assert tags.content == "b_roll"
    assert tags.audio == "music"
    assert tags.pace == "fast_cut"


def test_title_card():
    sc = MediaUnit(index=0, start_time=0.0, end_time=2.0)
    f = _feat(motion=0.1, face_ratio=0.0, text_score=0.2,
              speech_ratio=0.0, music_ratio=0.0, silence_ratio=1.0)
    tags = classify(sc, f, SemanticConfig())
    assert tags.content == "title_card"
    assert tags.audio == "silence"


def test_no_audio():
    sc = MediaUnit(index=0, start_time=0.0, end_time=2.0)
    tags = classify(sc, _feat(), SemanticConfig(), audio_available=False)
    assert tags.audio == "no_audio"


def test_long_take():
    sc = MediaUnit(index=0, start_time=0.0, end_time=10.0)
    f = _feat(motion=1.0, face_ratio=0.0, text_score=0.0, music_ratio=0.6, silence_ratio=0.1)
    tags = classify(sc, f, SemanticConfig())
    assert tags.pace == "long_take"


def test_bw_motion_uses_higher_threshold():
    # 黑白片颗粒让运动值偏高, 3.0 在彩色片判 dynamic, 黑白片应回落为 smooth
    sc = MediaUnit(index=0, start_time=0.0, end_time=5.0)
    f = _feat(motion=3.0, face_ratio=0.0, text_score=0.01, is_bw=True)
    tags = classify(sc, f, SemanticConfig())
    assert tags.shot_type == "smooth"


def test_bw_text_uses_higher_threshold():
    # 黑白片 0.07 边缘密度不再误判 text_overlay
    sc = MediaUnit(index=0, start_time=0.0, end_time=5.0)
    f = _feat(motion=1.0, face_ratio=0.0, text_score=0.07, is_bw=True)
    tags = classify(sc, f, SemanticConfig())
    assert tags.content == "b_roll"


def test_color_keeps_original_thresholds():
    # 彩色片仍用原阈值: 0.07 > 0.05 仍判 text_overlay, 3.0 > 2.5 仍判 dynamic
    sc = MediaUnit(index=0, start_time=0.0, end_time=5.0)
    f = _feat(motion=3.0, face_ratio=0.0, text_score=0.07, is_bw=False)
    tags = classify(sc, f, SemanticConfig())
    assert tags.shot_type == "dynamic"
    assert tags.content == "text_overlay"
