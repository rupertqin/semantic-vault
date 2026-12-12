"""截断/退化输出: 当场重试与「坏结果不入库」的护栏。

实测这批坏数据的两个形态:
- 刷屏字符: 320 个 '!' 正好撞 max_tokens;
- 整句复读: 同一句重复到 430+ 字符才被硬停。
两者都不会被「同参数重跑」修好 —— 贪心解码(temperature=0)是确定性的,
换采样参数才有意义, 这也是这些用例的核心断言。
"""
import numpy as np

from semantic_vault import caption
from semantic_vault.caption import _is_degenerate
from semantic_vault.config import CaptionConfig
from semantic_vault.models import MediaUnit

OK_TEXT = (
    "场景：昏暗的室内\n人物：一个黑发男子\n动作：坐着沉思\n"
    "叙事：孤独的氛围\n情绪：孤独\n景别：中景\n内容：人物"
)


def _frame():
    return np.zeros((8, 8, 3), dtype=np.uint8)


def test_degenerate_detects_character_spam():
    assert _is_degenerate("!" * 320)
    assert _is_degenerate("哈" * 40)


def test_degenerate_detects_sentence_loop():
    unit = "黑暗中，手握刀片，动作紧张。神秘氛围。"
    assert _is_degenerate(unit * 6)


def test_degenerate_keeps_normal_caption():
    assert not _is_degenerate(OK_TEXT)
    # 字段值里反复出现的「无」是正常输出, 不能当复读
    assert not _is_degenerate(
        "场景：无\n人物：无\n动作：无\n叙事：无\n情绪：中性\n景别：中景\n内容：人物"
    )
    assert not _is_degenerate("")


def test_retry_keeps_first_greedy_then_switches_sampling(monkeypatch):
    """首次仍走贪心(与历史输出一致), 只有重试才换采样参数。"""
    calls = []

    def fake_generate(model_pack, path, mcfg, *, temperature=0.0, repetition_penalty=None):
        calls.append((temperature, repetition_penalty))
        if len(calls) == 1:
            return "!" * 320, True
        return OK_TEXT, False

    monkeypatch.setattr(caption, "_generate", fake_generate)
    res = caption._describe_frames([_frame()], {}, CaptionConfig())

    assert len(calls) == 2
    assert calls[0] == (0.0, None)          # 首跑默认解码
    assert calls[1][0] > 0                  # 重试换了温度
    assert "昏暗的室内" in res.description
    assert res.truncated is False


def test_drops_output_when_retry_also_fails(monkeypatch):
    """重试后仍截断 -> 不入库(description 空), 但 raw 保留供 --dump 复核。"""
    monkeypatch.setattr(caption, "_generate", lambda *a, **k: ("!" * 320, True))
    res = caption._describe_frames([_frame()], {}, CaptionConfig())

    assert res.description == ""
    assert res.truncated is True
    assert "!" in res.raw


def test_retry_disabled_calls_model_once(monkeypatch):
    calls = []

    def fake_generate(*args, **kwargs):
        calls.append(1)
        return "!" * 320, True

    monkeypatch.setattr(caption, "_generate", fake_generate)
    res = caption._describe_frames(
        [_frame()], {}, CaptionConfig(retry_truncated=0)
    )

    assert len(calls) == 1
    assert res.description == ""


def test_scene_description_shifts_frame_when_midpoint_always_degrades(monkeypatch):
    """中点帧稳定触发退化时, 换到场景 20%/80% 处再抽(实测能救回)。"""
    calls = []

    def fake_describe(frames, model_pack, mcfg):
        calls.append(frames[0].mean())
        if len(calls) == 1:
            return caption.CaptionResult(truncated=True)
        return caption.CaptionResult(description="场景：换帧后正常")

    monkeypatch.setattr(caption, "_describe_frames", fake_describe)
    monkeypatch.setattr(caption, "_read_at", lambda cap, t, fps, scene: _frame())

    scene = MediaUnit(index=0, start_time=0.0, end_time=10.0)
    res = caption.scene_description(object(), scene, 24.0, {}, CaptionConfig())

    assert res.description == "场景：换帧后正常"
    assert len(calls) == 2


def test_scene_description_does_not_shift_when_retry_disabled(monkeypatch):
    calls = []
    monkeypatch.setattr(
        caption, "_describe_frames",
        lambda frames, model_pack, mcfg: (calls.append(1), caption.CaptionResult(truncated=True))[1],
    )
    monkeypatch.setattr(caption, "_read_at", lambda cap, t, fps, scene: _frame())

    scene = MediaUnit(index=0, start_time=0.0, end_time=10.0)
    caption.scene_description(object(), scene, 24.0, {}, CaptionConfig(retry_truncated=0))

    assert len(calls) == 1      # 关掉重试就只试一次


def test_degenerate_text_is_not_counted_when_another_frame_is_good(monkeypatch):
    """多帧时坏一帧不该让整条结果报废。"""
    outputs = iter([("!" * 320, True), (OK_TEXT, False)])
    monkeypatch.setattr(caption, "_generate", lambda *a, **k: next(outputs))

    res = caption._describe_frames([_frame(), _frame()], {}, CaptionConfig(retry_truncated=0))

    assert "昏暗的室内" in res.description
    assert res.truncated is False
