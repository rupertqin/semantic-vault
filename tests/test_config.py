from semantic_video.config import Config


def test_defaults():
    c = Config()
    assert c.detection.method == "adaptive"
    assert c.detection.min_duration == 0.5
    assert c.detection.frame_skip == 0
    assert c.tagging.face == 0.35
    assert c.database.path is None
    assert c.jobs == 1


def test_from_dict_overrides():
    c = Config.from_dict(
        {"detection": {"method": "adaptive", "threshold": 5.0}, "tagging": {"fight": 10.0}, "jobs": 3}
    )
    assert c.detection.method == "adaptive"
    assert c.detection.threshold == 5.0
    assert c.tagging.fight == 10.0
    assert c.jobs == 3


def test_from_dict_ignores_unknown_keys():
    c = Config.from_dict({"detection": {"nope": 1}, "bogus": {"x": 1}})
    assert c.detection.method == "adaptive"


def test_from_file_missing_returns_defaults(tmp_path):
    c = Config.from_file(str(tmp_path / "missing.yaml"))
    assert c.detection.method == "adaptive"


def test_from_file_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("database:\n  path: /tmp/foo.db\n")
    c = Config.from_file(str(p))
    assert c.database.path == "/tmp/foo.db"


def test_nested_sections():
    c = Config.from_dict(
        {
            "audio": {
                "segmentation": {"enabled": True, "min_duration": 2.0},
                "clap": {"top_k": 5, "labels": {"雨声": "rain"}},
                "dsp": {"n_fft": 1024},
            },
            "image": {"ocr": False, "ocr_max_side": 800},
        }
    )
    assert c.audio.segmentation.enabled is True
    assert c.audio.segmentation.min_duration == 2.0
    assert c.audio.clap.top_k == 5
    assert c.audio.clap.labels == {"雨声": "rain"}
    assert c.audio.dsp.n_fft == 1024
    assert c.image.ocr is False
    assert c.image.ocr_max_side == 800
    # 未覆盖的嵌套字段仍是默认值
    assert c.audio.dsp.hop == 512


def test_nested_sections_ignore_unknown():
    c = Config.from_dict({"audio": {"dsp": {"nope": 1}, "nope": 2}})
    assert c.audio.dsp.n_fft == 2048


def test_caption_prompt_and_tag_dict_share_one_vocab():
    """prompt / 解析器 / 标签字典必须同源, 否则加词只改一处会漂移。"""
    from semantic_video.config import (
        CROWD_LABELS, ERA_LABELS, MOOD_LABELS, OBJECT_LABELS, SHOT_SCALE_LABELS,
        USE_LABELS, build_caption_prompt,
    )
    from semantic_video.db import DEFAULT_TAGS

    prompt = build_caption_prompt()
    assert all(m in prompt for m in MOOD_LABELS)
    assert all(s in prompt for s in SHOT_SCALE_LABELS)
    assert "中性" in prompt          # 没有退路模型只会硬挑强情绪
    # 逐行示例是解析器能工作的前提: 只列字段清单时模型会「只输出值」
    assert "字段名：内容" in prompt
    assert "场景：夜晚的城市街道" in prompt
    assert prompt.count("\n") >= 11
    # 附加维度也要进 prompt, 且每个维度名各出现一次
    for labels in (CROWD_LABELS, ERA_LABELS, USE_LABELS, OBJECT_LABELS):
        assert all(item in prompt for item in labels)

    # 标签字典是三列 (名称, 中文类别, dimension_key), 见 ADR 0008
    categories = {name: category for name, category, _dim in DEFAULT_TAGS}
    dimensions = {(dim, name) for name, _category, dim in DEFAULT_TAGS}
    assert categories["中性"] == "情绪"
    assert categories["空镜"] == "景别"
    assert categories["单人"] == "人群"
    assert categories["当代"] == "时代"
    assert categories["氛围空镜"] == "用途"
    assert categories["交通工具"] == "物件"
    assert categories["满屏文字"] == "文字量"
    # 新标签不能抢既有维度的名字(同一维度内名称唯一)
    assert categories["人物"] == "内容"
    assert categories["车辆"] == "内容"
    assert "文字" not in USE_LABELS
    # 维度隔离: 同名标签在视频与音频是两个维度, 不再互相覆盖
    assert ("video.emotion", "温馨") in dimensions
    assert ("audio.emotion", "温馨") in dimensions
    assert ("video.visual_use", "氛围空镜") in dimensions
    assert ("audio.role", "背景音乐") in dimensions
    assert ("video.content", "人物") in dimensions
    # 图片复用语汇, 但不含只对视频成立的维度
    assert ("image.content", "人物") in dimensions
    assert not any(dim == "image.camera_move" for dim, _name in dimensions)


def test_caption_fields_are_single_source():
    """13 字段的集合与顺序只由 CAPTION_FIELDS 定义, prompt/解析/双轴都从它派生。"""
    from semantic_video.config import (
        AROUSAL_LABELS, AROUSAL_VALUES, CAPTION_FIELDS, DESCRIPTION_FIELDS,
        VALENCE_LABELS, VALENCE_VALUES, build_caption_prompt,
    )

    assert len(CAPTION_FIELDS) == 13
    assert CAPTION_FIELDS[:4] == DESCRIPTION_FIELDS == ("场景", "人物", "动作", "叙事")
    assert CAPTION_FIELDS[4:7] == ("情绪", "效价", "唤醒")
    # 双轴: 档位与数值一一对应(数值只给检索排序用, 不是模型概率)
    assert set(VALENCE_VALUES) == set(VALENCE_LABELS)
    assert set(AROUSAL_VALUES) == set(AROUSAL_LABELS)
    assert sorted(VALENCE_VALUES.values()) == [-1.0, 0.0, 1.0]
    assert sorted(AROUSAL_VALUES.values()) == [0.0, 1.0, 2.0]
    prompt = build_caption_prompt()
    assert "十三个字段" in prompt
    for field in CAPTION_FIELDS:
        assert f"{field}（" in prompt, f"字段要求段缺 {field}"
        assert f"{field}：" in prompt, f"示例段缺 {field}"


def test_caption_prompt_variants_only_differ_in_examples():
    """A/B 三变体字段集合与顺序完全一致, 差异只能在示例段。"""
    from semantic_video.config import (
        CAPTION_FIELDS, CAPTION_PROMPT_VARIANTS, caption_example_block,
        caption_example_values, caption_requirements_block,
        build_caption_prompt, build_caption_prompt_variant,
    )

    assert CAPTION_PROMPT_VARIANTS == ("base", "no_examples", "balanced")
    base = build_caption_prompt_variant("base")
    assert base == build_caption_prompt()          # 生产入口 = base 变体
    assert build_caption_prompt_variant("nope") == base   # 未知变体回退基线

    requirements = caption_requirements_block()
    for variant in CAPTION_PROMPT_VARIANTS:
        prompt = build_caption_prompt_variant(variant)
        assert prompt.endswith(requirements), variant
        for field in CAPTION_FIELDS:
            assert f"{field}（" in prompt, f"{variant} 缺字段要求 {field}"

    # no_examples 真的没有示例行; 另两个都有 13 行示例
    assert caption_example_block("no_examples") == ""
    assert caption_example_values("no_examples") == {}
    for variant in ("base", "balanced"):
        values = caption_example_values(variant)
        assert set(values) == set(CAPTION_FIELDS)

    # 均衡示例: 封闭词表字段的取值必须在词表内, 且不与基线高频词重合
    from semantic_video.config import (
        AROUSAL_LABELS, CROWD_LABELS, ERA_LABELS, MOOD_LABELS, OBJECT_LABELS,
        SHOT_SCALE_LABELS, USE_LABELS, VALENCE_LABELS,
    )

    closed = {
        "情绪": MOOD_LABELS, "效价": VALENCE_LABELS, "唤醒": AROUSAL_LABELS,
        "景别": SHOT_SCALE_LABELS, "人群": CROWD_LABELS, "时代": ERA_LABELS,
        "用途": USE_LABELS, "物件": OBJECT_LABELS,
        "内容": ("人物", "动物", "建筑", "风景", "车辆", "物品", "文字"),
    }
    balanced = caption_example_values("balanced")
    for field, labels in closed.items():
        assert balanced[field] in labels, f"均衡示例 {field}={balanced[field]} 不在词表内"
    base_values = caption_example_values("base")
    # 基线里最容易被照抄的几个词不能出现在均衡示例里
    for field in ("情绪", "景别", "人群", "用途", "内容", "效价", "唤醒"):
        assert balanced[field] != base_values[field], field
    # 双轴尤其不能拿中间档做示例: 模型会照着抄, 让 90%+ 的单元都变成「中性/中」,
    # 等于把两个轴废掉(实测过一版, 见 docs/reports/caption-ab/findings.md 第 5 节)
    assert balanced["效价"] != "中性" and balanced["唤醒"] != "中"
    # 反照抄提示只在 balanced 里
    assert "不要沿用示例里的词" in build_caption_prompt_variant("balanced")
    assert "不要沿用示例里的词" not in base


def test_ocr_video_facts_config():
    c = Config.from_dict({"ocr": {"video_frames": 3, "video_max_side": 960}})
    assert c.ocr.video_frames == 3
    assert c.ocr.video_max_side == 960
    d = Config.from_dict({})
    assert d.ocr.video_frames == 6
    assert d.ocr.video_max_side == 1280


def test_caption_prompt_variant_is_config_driven():
    """生产引导语变体由 CaptionConfig.prompt_variant 决定(换 prompt 必须整库重跑)。"""
    from semantic_video.config import CaptionConfig, build_caption_prompt

    cfg = CaptionConfig()
    assert cfg.prompt_variant == "base"
    assert cfg.vote_scope == "mood"            # 多帧只给情绪投票(实测其余维度三帧一致 84%+)
    assert cfg.multi_frame_min_duration == 0.0
    assert build_caption_prompt(cfg.prompt_variant) == build_caption_prompt("base")
    assert build_caption_prompt("balanced") != build_caption_prompt("base")
    # 未知变体回退 base, 不能悄悄产出一个没有示例的 prompt
    assert build_caption_prompt("nope") == build_caption_prompt("base")
