"""DSP 事实对结构候选的裁决(只否决, 不产生标签)。"""

from semantic_vault.evidence import (
    StructureFacts,
    denial,
    structure_blocker,
)
from semantic_vault.models import UnitFeatures


def _facts(**kwargs) -> StructureFacts:
    base = dict(duration=30.0, fade_in=None, fade_out=None, silence_ratio=0.0)
    base.update(kwargs)
    return StructureFacts(**base)


def test_from_features_maps_fields():
    feat = UnitFeatures(fade_in=0.82, fade_out=None, silence_ratio=0.04)
    facts = StructureFacts.from_features(feat, 97.5)
    assert facts.duration == 97.5
    assert facts.fade_in == 0.82
    assert facts.fade_out is None
    assert facts.silence_ratio == 0.04


def test_from_row_maps_fields_and_ignores_garbage():
    row = {"duration": "12.5", "fade_in": None, "fade_out": "x", "silence_ratio": 0}
    facts = StructureFacts.from_row(row)
    assert facts.duration == 12.5
    assert facts.fade_out is None          # 非数值 -> 没测到
    assert facts.silence_ratio == 0.0


def test_fade_in_veto():
    assert denial(_facts(fade_in=0.06), "渐入")            # 开头就满电平, 不可能渐入
    assert denial(_facts(fade_in=0.5), "渐入") == ""        # 有爬升 -> 放行
    assert denial(_facts(fade_in=None), "渐入") == ""       # 没测到不等于不存在


def test_fade_out_veto():
    assert denial(_facts(fade_out=0.02), "渐出")
    assert denial(_facts(fade_out=1.2), "渐出") == ""
    assert denial(_facts(fade_out=None), "渐出") == ""


def test_loop_veto():
    assert denial(_facts(duration=3.0), "循环")                     # 太短
    assert denial(_facts(fade_in=0.9), "循环")                      # 两端淡变太长
    assert denial(_facts(fade_out=0.9), "循环")
    assert denial(_facts(silence_ratio=0.3), "循环")                # 静音太多
    assert denial(_facts(fade_in=0.1, fade_out=0.1), "循环") == ""  # 干净 -> 放行


def test_unknown_tags_and_missing_facts_are_not_vetoed():
    facts = _facts()
    assert denial(facts, "爆发") == ""
    assert denial(facts, "衰减") == ""
    assert structure_blocker(facts)("结构", "渐入") is False


def test_blocker_only_touches_structure_dimension():
    """否决按维度收口: 别的维度出现同名标签也不能被误杀。"""
    block = structure_blocker(_facts(fade_in=0.01))
    assert block("结构", "渐入") is True
    assert block("情绪", "渐入") is False
    assert block("乐器", "钢琴") is False
