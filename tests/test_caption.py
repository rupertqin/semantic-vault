from dataclasses import replace

import numpy as np
import pytest

mlx_vlm = pytest.importorskip("mlx_vlm")

from semantic_vault import caption
from semantic_vault.caption import _generate, _nearest_sample, _parse
from semantic_vault.config import CaptionConfig
from semantic_vault.models import MediaUnit


class _FakeModel:
    config = object()


class _FakeResult:
    text = "场景：乡村。人物：农夫。动作：行走。叙事：宁静。"


def test_generate_returns_raw_text(monkeypatch):
    import mlx_vlm.prompt_utils

    monkeypatch.setattr(
        mlx_vlm.prompt_utils,
        "apply_chat_template",
        lambda processor, config, prompt, num_images: prompt,
    )

    captured = {}

    def fake_generate(model, processor, prompt, image, max_tokens):
        captured["image"] = image
        captured["max_tokens"] = max_tokens
        return _FakeResult()

    monkeypatch.setattr(mlx_vlm, "generate", fake_generate)

    pack = {"model": _FakeModel(), "processor": object()}
    cfg = CaptionConfig()
    out, truncated = _generate(pack, "/tmp/x.jpg", cfg)
    assert "场景" in out and "叙事" in out
    assert truncated is False            # 假结果没有 generation_tokens, 不判截断
    assert captured["image"] == "/tmp/x.jpg"
    assert captured["max_tokens"] == cfg.max_tokens


def test_parse_full_seven_fields():
    text = (
        "场景：一个阴郁的乡村道路\n"
        "人物：一个农夫和一匹马\n"
        "动作：马在拉车\n"
        "叙事：传达孤独艰辛的氛围\n"
        "情绪：悲伤、压抑\n"
        "景别：全景\n"
        "内容：人物"
    )
    r = _parse(text)
    assert "场景：一个阴郁的乡村道路" in r.description
    assert r.mood == ["悲伤", "压抑"]
    assert r.shot_scale == "全景"
    assert r.content == "人物"


def test_parse_filters_invalid_and_tolerates_noise():
    # 情绪里混入非法词; 景别非法时置空; 有无关开场白也能解析
    text = (
        "好的，以下是我的分析：\n"
        "场景：农舍前\n"
        "人物：无\n"
        "动作：静止\n"
        "叙事：平静\n"
        "情绪：开心、悲伤\n"
        "景别：大远景\n"  # 非法景别
        "内容：动物"
    )
    r = _parse(text)
    assert r.mood == ["悲伤"]          # "开心"不在合法情绪集, 被过滤
    assert r.shot_scale == ""          # "大远景"非法, 置空
    assert r.content == "动物"


def test_parse_strips_punctuation_and_mood_modifier():
    # 真实输出带句号、情绪带修饰词、内容多值
    text = (
        "场景：乡村农舍，石墙，木门，木制马车。\n"
        "人物：一个穿着长袍的人，站在马车旁边。\n"
        "动作：人走向马车，马站在马车旁边。\n"
        "叙事：日常生活的场景，农舍的日常活动。\n"
        "情绪：宁静，略带孤独。\n"
        "景别：中景。\n"
        "内容：人物/动物。"
    )
    r = _parse(text)
    assert r.shot_scale == "中景"
    assert r.mood == ["宁静", "孤独"]
    assert r.content == "人物"


def test_parse_content_synonym_normalization():
    assert _parse("内容：男子").content == "人物"
    assert _parse("内容：马").content == "动物"
    assert _parse("内容：谷仓").content == "建筑"
    assert _parse("内容：随便什么词").content == ""  # 未知词丢弃


def test_parse_neutral_mood():
    """「中性」是退路: 没有明显情绪的镜头不该被硬塞一个强情绪。"""
    r = _parse("情绪：中性")
    assert r.mood == ["中性"]


def test_parse_empty_text():
    r = _parse("")
    assert r.description == ""
    assert r.mood == []
    assert r.shot_scale == ""
    assert r.content == ""


def test_parse_extra_dimensions():
    text = (
        "场景：老式茶馆\n"
        "人物：两位老人\n"
        "动作：喝茶聊天\n"
        "叙事：闲适的午后\n"
        "情绪：宁静\n"
        "景别：中景\n"
        "内容：人物\n"
        "人群：双人\n"
        "时代：近代\n"
        "用途：人物素材\n"
        "物件：家具"
    )
    r = _parse(text)
    # 四行描述契约不变: 附加维度不能混进 description
    assert r.description == (
        "场景：老式茶馆\n人物：两位老人\n动作：喝茶聊天\n叙事：闲适的午后"
    )
    assert "人群" not in r.description and "物件" not in r.description
    assert r.crowd == "双人"
    assert r.era == "近代"
    assert r.usage == "人物素材"
    assert r.objects == "家具"


def test_parse_extra_dimensions_tolerate_missing_and_noise():
    # 老模型的七字段输出(没有新维度)仍可用
    r = _parse("场景：街头\n情绪：中性\n景别：全景\n内容：人物")
    assert r.description == "场景：街头"
    assert (r.crowd, r.era, r.usage, r.objects) == ("", "", "", "")
    # 自造词/带修饰的写法: 只认词表内的值, 修饰写法取子串
    r = _parse("人群：以单人为主\n时代：21世纪\n用途：空镜\n物件：一辆车")
    assert r.crowd == "单人"
    assert r.era == ""          # 「21世纪」不在词表: 丢弃而不是硬塞
    assert r.usage == ""        # 「空镜」不是「氛围空镜」: 丢弃
    assert r.objects == ""


def _frame(val=0):
    return np.full((8, 8, 3), val, dtype=np.uint8)


def test_pick_simplified_none_word():
    """模型常把「无物件 / 无人」简写成「无」：按词表里以「无」开头的词归一"""
    from semantic_vault.caption import _pick
    from semantic_vault.config import CROWD_LABELS, OBJECT_LABELS

    assert _pick("无", OBJECT_LABELS) == "无物件"
    assert _pick("无", CROWD_LABELS) == "无人"
    assert _pick("没有文字", OBJECT_LABELS) == ""


def test_describe_frames_merges_new_dimensions(monkeypatch):
    """多帧合并时新维度也要带出来，否则 describe_image/scene_description 会丢字段"""
    text = (
        "场景：街头\n人物：无\n动作：行走\n叙事：孤独\n情绪：中性\n景别：中景\n"
        "内容：人物\n人群：单人\n时代：当代\n用途：叙事镜头\n物件：无物件"
    )
    monkeypatch.setattr(caption, "_generate_with_retry", lambda *a, **k: (text, False))
    res = caption._describe_frames([_frame(10)], {}, CaptionConfig())
    assert res.crowd == "单人"
    assert res.era == "当代"
    assert res.usage == "叙事镜头"
    assert res.objects == "无物件"
    assert res.description == "场景：街头\n人物：无\n动作：行走\n叙事：孤独"


def test_nearest_sample_picks_closest_and_respects_gap():
    samples = [(0.0, _frame(1)), (5.0, _frame(2)), (10.0, _frame(3))]
    assert _nearest_sample(samples, 4.0, max_gap=2.0) is samples[1][1]
    # 偏差 2.5s > max_gap 2s -> 回退(None)
    assert _nearest_sample(samples, 7.5, max_gap=2.0) is None
    assert _nearest_sample([], 1.0, max_gap=2.0) is None


def test_scene_description_reuses_frames_without_seek(monkeypatch):
    """传入采样帧后不应再调用 _read_at(即不再随机 seek)。"""
    calls = {"n": 0}

    def _boom(*args, **kwargs):
        calls["n"] += 1
        raise AssertionError("不应回退到 _read_at")

    monkeypatch.setattr(caption, "_read_at", _boom)
    monkeypatch.setattr(
        caption, "_generate",
        lambda *a, **k: ("场景：森林\n人物：无\n动作：无\n叙事：无", False),
    )

    scene = MediaUnit(index=0, start_time=0.0, end_time=10.0, frame_start=0, frame_end=240)
    samples = [(0.0, _frame(10)), (5.0, _frame(20)), (10.0, _frame(30))]
    res = caption.scene_description(
        None, scene, 24.0, {}, CaptionConfig(max_frames=1), frames=samples
    )
    assert "森林" in res.description
    assert calls["n"] == 0


def test_scene_description_falls_back_to_seek_when_gap_too_large(monkeypatch):
    """最近采样帧离中点过远时仍走精确 seek。"""
    calls = {"n": 0}

    def _read(cap, t, fps, scene):
        calls["n"] += 1
        return _frame(99)

    monkeypatch.setattr(caption, "_read_at", _read)
    monkeypatch.setattr(
        caption, "_generate",
        lambda *a, **k: ("场景：草地\n人物：无\n动作：无\n叙事：无", False),
    )

    scene = MediaUnit(index=0, start_time=0.0, end_time=60.0, frame_start=0, frame_end=1440)
    samples = [(0.0, _frame(10)), (59.0, _frame(20))]  # 离中点 30s 太远
    res = caption.scene_description(
        object(), scene, 24.0, {}, CaptionConfig(max_frames=1, reuse_max_gap=2.0),
        frames=samples,
    )
    assert "草地" in res.description
    assert calls["n"] == 1


# ---- ADR 0009: 13 字段 / 情绪双轴 / 三帧投票 ----

_FIELD_TEXT = (
    "场景：{scene}\n人物：{person}\n动作：{act}\n叙事：{story}\n"
    "情绪：{mood}\n效价：{valence}\n唤醒：{arousal}\n景别：{shot}\n"
    "内容：{content}\n人群：{crowd}\n时代：{era}\n用途：{usage}\n物件：{objects}"
)


def _text(**kw) -> str:
    base = dict(
        scene="街头", person="无", act="行走", story="平静", mood="中性",
        valence="中性", arousal="低", shot="中景", content="人物",
        crowd="单人", era="当代", usage="叙事镜头", objects="无物件",
    )
    base.update(kw)
    return _FIELD_TEXT.format(**base)


def test_parse_all_thirteen_fields():
    from semantic_vault.config import CAPTION_FIELDS

    r = _parse(_text())
    assert len(CAPTION_FIELDS) == 13
    # 描述仍是四行契约, 双轴/其它维度不进 description
    assert r.description == "场景：街头\n人物：无\n动作：行走\n叙事：平静"
    assert (r.valence, r.arousal) == (0.0, 0.0)


def test_parse_emotion_axes_map_labels_to_values():
    from semantic_vault.config import AROUSAL_VALUES, VALENCE_VALUES

    r = _parse("效价：负面\n唤醒：高")
    assert r.valence == VALENCE_VALUES["负面"] == -1.0
    assert r.arousal == AROUSAL_VALUES["高"] == 2.0

    # 词表外的回答留 None(不猜中间值), 与其它受限维度一致
    r = _parse("效价：说不清\n唤醒：非常")
    assert r.valence is None and r.arousal is None


def test_parse_old_eleven_field_output_still_works():
    """老模型/老库的输出没有双轴两行: 解析仍要正常, 双轴为 None。"""
    r = _parse("场景：农舍\n情绪：宁静\n景别：全景\n内容：建筑")
    assert r.description == "场景：农舍"
    assert r.valence is None and r.arousal is None
    assert r.mood == ["宁静"]


def _run_frames(monkeypatch, texts, **cfg_kw):
    it = iter(texts)
    monkeypatch.setattr(caption, "_generate_with_retry", lambda *a, **k: (next(it), False))
    cfg = replace(CaptionConfig(), **{"vote_scope": "all", **cfg_kw})
    return caption._describe_frames([_frame(10) for _ in texts], {}, cfg)


def test_describe_frames_majority_vote(monkeypatch):
    res = _run_frames(monkeypatch, [
        _text(mood="紧张", shot="中景", valence="负面", arousal="高"),
        _text(mood="孤独", shot="全景", valence="负面", arousal="高"),
        _text(mood="紧张", shot="中景", valence="中性", arousal="中"),
    ])
    assert res.frame_count == 3
    # 情绪: 紧张 2/3 胜出, 孤独只有 1/3 支持 -> 丢弃(不再是并集)
    assert res.mood == ["紧张"]
    assert res.support["情绪:紧张"] == 2
    # 单值维度: 多数
    assert res.shot_scale == "中景"
    assert res.support["景别:中景"] == 2
    # 双轴: 数值多数
    assert res.valence == -1.0
    assert res.arousal == 2.0


def test_describe_frames_tie_uses_most_complete_frame(monkeypatch):
    texts = [
        _text(shot="中景"),
        _text(shot="全景"),
        _text(shot=""),          # 这一帧少一个字段, 完整度最低
    ]
    res = _run_frames(monkeypatch, texts)
    # 中景/全景各 1 票 -> 取最完整那一帧(第一帧)的值
    assert res.shot_scale == "中景"
    assert res.support["景别:中景"] == 1


def test_describe_frames_no_mood_consensus(monkeypatch):
    res = _run_frames(monkeypatch, [
        _text(mood="紧张"), _text(mood="孤独"), _text(mood="神秘"),
    ])
    # 三帧各说一个 -> 没有 ≥2 帧支持的情绪, 宁可留空也不取并集
    assert res.mood == []
    assert res.support.get("情绪:紧张") is None


def test_describe_frames_description_is_single_best_frame(monkeypatch):
    res = _run_frames(monkeypatch, [
        _text(scene="街头", story="平静", shot="中景"),
        _text(scene="森林", story="神秘", shot="中景"),
    ])
    # 描述取最完整那一帧, 不再 " / ".join(两段拼接会污染 FTS 与下游分段契约)
    assert res.description.startswith("场景：街头")
    assert " / " not in res.description


def test_describe_frames_dropped_frame_not_counted(monkeypatch):
    calls = {"n": 0}

    def fake(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            return ("", False)          # 该帧没有输出
        return (_text(), False)

    monkeypatch.setattr(caption, "_generate_with_retry", fake)
    cfg = replace(CaptionConfig(), vote_scope="all")
    res = caption._describe_frames([_frame(1), _frame(2), _frame(3)], {}, cfg)
    assert res.frame_count == 2         # 证据只数成功解析的帧
    assert res.support["景别:中景"] == 2


# ---- vote_scope="mood": 只有情绪投票, 其余维度取最完整那一帧(生产默认)


def test_mood_only_votes_emotion_but_takes_single_frame_dims(monkeypatch):
    res = _run_frames(
        monkeypatch,
        [
            _text(mood="紧张", shot="中景", valence="负面", arousal="高"),
            _text(mood="紧张", shot="全景", valence="中性", arousal="中"),
            _text(mood="孤独", shot="近景", valence="正面", arousal="低"),
        ],
        vote_scope="mood",
    )
    assert res.mood == ["紧张"]                       # 情绪仍多帧投票
    assert res.support["情绪:紧张"] == 2
    # 景别/双轴取最完整那一帧(三帧一样完整 -> 第一帧), 不做多数投票
    assert res.shot_scale == "中景"
    assert (res.valence, res.arousal) == (-1.0, 2.0)
    # 这些维度没有多帧证据 -> 不写 support(否则前端会误读成 "1/3 支持")
    assert "景别:中景" not in res.support
    assert res.frame_count == 3                       # 事实: 确实分析了 3 帧


def test_merge_frames_mood_only_without_model():
    """合并逻辑是纯函数: 直接喂解析结果, 不加载模型也能验证。"""
    parsed = [_parse(_text(mood="紧张", shot="中景")), _parse(_text(mood="紧张", shot="全景"))]
    merged = caption._merge_frames(parsed, vote_scope="mood")
    assert merged.mood == ["紧张"] and merged.support == {"情绪:紧张": 2}
    assert merged.shot_scale == "中景"                # 最完整帧(并列取靠前)
    assert merged.frame_count == 2

    # all: 所有维度都投票, 并列取最完整帧
    merged = caption._merge_frames(parsed, vote_scope="all")
    assert merged.shot_scale == "中景"
    assert merged.support["景别:中景"] == 1


def test_mood_only_needs_two_frames():
    """只有一帧时 mood_only 退化为直接取该帧结果(不要求 2 票)。"""
    merged = caption._merge_frames([_parse(_text(mood="紧张"))], vote_scope="mood")
    assert merged.mood == ["紧张"] and merged.frame_count == 1
    # 只有一帧时没有"多帧"可言: 各维度都是 1/1, 照旧写 support
    assert merged.support["情绪:紧张"] == 1
    assert merged.support["景别:中景"] == 1


def test_parse_valence_alias_zhong():
    """模型会把「中性」缩写成「中」(与唤醒档位同字): 精确别名要认, 但不能宽到吞掉别的词。"""
    assert _parse("效价：中").valence == 0.0
    assert _parse("效价：中间调").valence is None      # 不是精确值 -> 仍不猜
    assert _parse("效价：中性").valence == 0.0


def test_object_and_content_synonyms_cover_balanced_vocabulary():
    """模型爱说具体名词(手机/床单/酒杯): 归一到粗类目, 否则整个字段被丢。

    A/B 实测 balanced 变体 57/200 丢物件、29/200 丢内容, 全是"词表外但语义明确"的词。
    """
    r = _parse("物件：手机\n内容：家具")
    assert r.objects == "电子设备"
    assert r.content == "物品"
    r = _parse("物件：床单\n内容：自然物")
    assert r.objects == "家具"
    assert r.content == "风景"
    # 词表内的值优先(不被同义词抢走), 完全不认识的词仍然丢弃
    r = _parse("物件：无物件\n内容：人物")
    assert r.objects == "无物件" and r.content == "人物"
    r = _parse("物件：神秘装置\n内容：不明")
    assert r.objects == "" and r.content == ""
