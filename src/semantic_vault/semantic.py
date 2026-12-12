"""语义判定: 由数值特征推导单元语义标签与剪辑建议。"""
from __future__ import annotations

from .config import SemanticConfig
from .models import MediaUnit, UnitFeatures, UnitTags


def _suggest(tags: UnitTags) -> str:
    if tags.content == "talking_head":
        return "口播/访谈片段" if tags.audio == "speech" else "人物镜头"
    if tags.content == "title_card":
        return "标题/字幕卡"
    if tags.content == "text_overlay":
        return "带字幕/说明的镜头"
    if tags.pace == "fast_cut":
        return "快切转场"
    if tags.audio == "music" and tags.shot_type in ("smooth", "dynamic"):
        return "氛围空镜(配乐)"
    if tags.audio == "silence":
        return "静音片段(可配音/字幕)"
    return "空镜/一般素材"


def classify(
    scene: MediaUnit,
    feat: UnitFeatures,
    scfg: SemanticConfig,
    audio_available: bool = True,
) -> UnitTags:
    """把特征映射为语义标签。"""
    tags = UnitTags()

    # 黑白片颗粒会让运动/文字偏大, 用更高的覆盖阈值
    bw = bool(feat.is_bw)
    motion_static = scfg.bw_motion_static if bw else scfg.motion_static
    motion_smooth = scfg.bw_motion_smooth if bw else scfg.motion_smooth
    text_thr = scfg.bw_text_score if bw else scfg.text_score

    # 镜头类型(依据运动量)
    m = feat.motion
    if m is None:
        tags.shot_type = "unknown"
    elif m < motion_static:
        tags.shot_type = "static"
    elif m < motion_smooth:
        tags.shot_type = "smooth"
    else:
        tags.shot_type = "dynamic"

    # 内容类型
    face = feat.face_ratio
    text = feat.text_score
    if face is not None and face >= scfg.face_ratio:
        tags.content = "talking_head"
    elif text is not None and text >= text_thr and scene.duration <= scfg.pace_slow:
        tags.content = "title_card"
    elif text is not None and text >= text_thr:
        tags.content = "text_overlay"
    else:
        tags.content = "b_roll"

    # 音频类型
    sil = feat.silence_ratio
    if not audio_available:
        tags.audio = "no_audio"
    elif sil is not None and sil >= scfg.silence_ratio:
        tags.audio = "silence"
    elif feat.speech_ratio is not None and feat.speech_ratio >= scfg.speech_ratio:
        tags.audio = "speech"
    elif feat.music_ratio is not None and feat.music_ratio >= scfg.music_ratio:
        tags.audio = "music"
    else:
        tags.audio = "mixed"

    # 节奏
    d = scene.duration or 0.0
    if d < scfg.pace_fast:
        tags.pace = "fast_cut"
    elif d < scfg.pace_slow:
        tags.pace = "normal"
    elif d < scfg.pace_long:
        tags.pace = "slow"
    else:
        tags.pace = "long_take"

    tags.suggested_use = _suggest(tags)
    return tags
