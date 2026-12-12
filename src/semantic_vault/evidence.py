"""用已测量的 DSP 事实**裁决** CLAP 的结构候选(只否决, 不产生标签)。

ADR 0002 的边界: DSP 不根据阈值**造**语义标签 —— 频谱质心高不等于"情绪明亮"。
这里守同一条边界, 只是允许 DSP 做另一件事: 在两个 CLAP 候选之间用**实测值**否掉
物理上不成立的选项。事实与语义仍然分工:

- "这条音频听起来是渐入" 由 CLAP 给候选与分数, 标签来源始终记 ``clap``;
- "这条音频起音 0.06s、开头没有爬升" 由 DSP 给测量值, 它单独永远不产生标签。

只有三项有干净的测量依据(其余交回 CLAP):

===========  ================================  =============================================
候选标签      物理先决条件                     测量依据
===========  ================================  =============================================
渐入          开头有起音爬升                    ``fade_in`` >= 0.20s(否则一上来就满电平)
渐出          结尾有尾部衰减                    ``fade_out`` >= 0.20s(否则骤然收尾)
循环          两端干净、够长、静音少            淡入/淡出 <= 0.30s, 静音 <= 10%, 时长 >= 5s
===========  ================================  =============================================

``None`` 表示"没测到"(起音爬升超过 ``audio.dsp.fade_seconds`` 的 1.5s 窗口, 或整段全
静音), **不等于"不存在"**, 所以一律不否决 —— 宁可留着 uncertain, 也不做无依据的剔除。

``爆发``/``衰减`` 需要包络细节(起音前后的 crest 变化), 当前 DSP 只给段内聚合值,
不足以裁决, 因此不做: **只有"能测"的才允许裁决**, 这是本模块的唯一准入条件。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

log = logging.getLogger(__name__)

# 阈值是 DSP 的测量尺度(秒/比例), 与 CLAP 的余弦分数无关, 不要混在一起调。
FADE_MIN = 0.20          # 淡入/淡出短于此 = 立刻起音 / 骤然收尾
LOOP_FADE_MAX = 0.30     # 两端淡变长于此 = 接不上(比 catalog.is_loopable 的 0.2 略宽, 只做否决)
LOOP_SILENCE_MAX = 0.10
LOOP_MIN_DURATION = 5.0

# 被裁决的维度名(与 config.DEFAULT_CLAP_LABELS 的维度名一致)
STRUCTURE_DIMENSION = "结构"


def _num(value: Any) -> Optional[float]:
    """安全转 float; None/非数值 -> None(表示"没测到", 不参与否决)。"""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class StructureFacts:
    """裁决结构候选所需的实测事实(全部可为 None = 没测到)。"""

    duration: Optional[float] = None
    fade_in: Optional[float] = None
    fade_out: Optional[float] = None
    silence_ratio: Optional[float] = None

    @classmethod
    def from_features(cls, feat: Any, duration: Optional[float] = None) -> "StructureFacts":
        """从 ``UnitFeatures``(analyze 路径)构造。"""
        return cls(
            duration=_num(duration),
            fade_in=_num(getattr(feat, "fade_in", None)),
            fade_out=_num(getattr(feat, "fade_out", None)),
            silence_ratio=_num(getattr(feat, "silence_ratio", None)),
        )

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "StructureFacts":
        """从库里的一行 units(重算标签路径, 不再解码音频)构造。"""
        return cls(
            duration=_num(row.get("duration")),
            fade_in=_num(row.get("fade_in")),
            fade_out=_num(row.get("fade_out")),
            silence_ratio=_num(row.get("silence_ratio")),
        )


def denial(facts: StructureFacts, tag: str) -> str:
    """返回否决理由; 空字符串表示不否决(证据不足或条件成立)。"""
    if tag == "渐入":
        if facts.fade_in is not None and facts.fade_in < FADE_MIN:
            return f"实测淡入 {facts.fade_in:.2f}s, 开头没有爬升"
    elif tag == "渐出":
        if facts.fade_out is not None and facts.fade_out < FADE_MIN:
            return f"实测淡出 {facts.fade_out:.2f}s, 结尾没有衰减"
    elif tag == "循环":
        if facts.duration is not None and facts.duration < LOOP_MIN_DURATION:
            return f"时长 {facts.duration:.1f}s 太短, 铺不了循环"
        if facts.fade_in is not None and facts.fade_in > LOOP_FADE_MAX:
            return f"淡入 {facts.fade_in:.2f}s 太长, 接不回开头"
        if facts.fade_out is not None and facts.fade_out > LOOP_FADE_MAX:
            return f"淡出 {facts.fade_out:.2f}s 太长, 接不回开头"
        if facts.silence_ratio is not None and facts.silence_ratio > LOOP_SILENCE_MAX:
            return f"静音占比 {facts.silence_ratio:.0%} 太高, 循环会断"
    return ""


def structure_blocker(
    facts: StructureFacts, dimension: str = STRUCTURE_DIMENSION
) -> Callable[[str, str], bool]:
    """生成 ``(维度, 标签) -> 是否否决`` 的谓词, 交给 :func:`clap.tag_labels`。

    只对 ``dimension`` 生效(默认「结构」), 其余维度一律放行 —— 情绪/乐器/风格
    没有可测量的物理先决条件, 那边只能靠措辞一致性或多窗口投票。
    """

    def block(dim: str, tag: str) -> bool:
        if dim != dimension:
            return False
        reason = denial(facts, tag)
        if not reason:
            return False
        log.debug("[evidence] 否决「%s」: %s", tag, reason)
        return True

    return block
