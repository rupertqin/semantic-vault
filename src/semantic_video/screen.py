"""画面判定: 广告 / 文字卡 / 文字量 / 贴底字幕带。

输入是 :mod:`semantic_video.textfacts` 产出的逐帧行框(``ocr_frames`` 的 JSON),
不碰视频、不跑 OCR —— 有行框就能重判, 毫秒级, 换词表/调阈值不必重采帧。

判定只在分析侧做一次, 结果写进 ``units``::

    is_ad / ad_hits / text_card / text_level / has_subtitle / subtitle_band /
    screen_version

生成侧(genVideo)只读这几列, 不再自带关键词表与阈值 —— 两个仓库各写一套迟早漂移,
同一画面两边给不同结论比不产出更糟。

词表来自 :mod:`semantic_video.ads`(唯一来源), 阈值来自 ``config.yaml`` 的
``screen`` 段。改词表/阈值时把 ``screen.version`` +1, 库里旧版本的结果自动视为过期。

``version == 0`` 表示没判出结论(行框为空/坏 JSON), 调用方据此不写库, 别把
「没算过」写成「算过且不是广告」。
"""
from __future__ import annotations

import json
import logging
import re
import statistics
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from . import ads
from .config import ScreenConfig

log = logging.getLogger(__name__)

# 文字卡(演职员表 / 标题卡)几何判据: 行都短、都靠画面中线, 且不在底部字幕区。
# 比「画面暗、文字占比小」这类像素阈值稳: 普通夜景里的亮点不会被误判成文字。
CARD_LINE_MAX_WIDTH = 0.75            # 单行宽度上限(占画面宽), 再宽就是正文/字幕
CARD_LINES_CENTER_X = (0.15, 0.85)    # 多行卡: 每行中心 x 的范围
CARD_LINES_CENTER_Y = (0.12, 0.86)    # 多行卡: 每行中心 y 的范围(底部字幕在 0.86 以下)
CARD_SINGLE_CENTER_X = 0.18           # 单行卡: 中心离中线不超过该比例
CARD_SINGLE_CENTER_Y = (0.25, 0.75)

TEXT_LEVELS: tuple[str, ...] = ("none", "sparse", "dense")

# 字幕是底部 1-2 行短句；4 行以上一整块是演职员表/片头片尾名单，不能算字幕。
SUBTITLE_MAX_LINES = 3
# 贴底字幕通常成句、大致居中；衣服 logo / 台标那种右下角窄条不算。
SUBTITLE_LINE_MIN_WIDTH = 0.10
SUBTITLE_LINE_CENTER_X = (0.12, 0.88)


@dataclass
class ScreenVerdict:
    """一个单元的画面判定; ``version == 0`` 表示没判出结论。"""

    is_ad: bool = False
    ad_hits: str = ""               # 「娱乐城、百家乐」; 无命中为空
    text_card: bool = False
    text_level: str = "none"        # none | sparse | dense(满屏文字)
    has_subtitle: bool = False
    subtitle_band: float = 0.0      # 要裁掉的底部比例, 0 ~ 0.25
    text_lines: int = 0             # 单帧最多行数，用来区分字幕与演职员表
    version: int = 0


def _normalize(text: str) -> str:
    """OCR 文本归一化: 空白压成一个空格 + 小写(中文不受影响, 英文关键词按小写匹配)。"""
    return re.sub(r"\s+", " ", text or "").lower()


# 画面判定只认高精度模式: 网址/域名/邀请码。``phone``(任何 11 位数字)与
# ``contact``(tg/line/qq 后跟任意 3 字符)在 OCR 文本上误报极多(实测把
# 「linE DIRECTORS」判成联系方式), 让正常画面凑出广告证据, 因此不参与判定。
_SCREEN_PATTERNS = frozenset({"url", "domain", "invite"})


def _patterns(text: str) -> list[str]:
    """网址/域名/邀请码: 通用广告线索, 与关键词一起作为弱证据。

    同一段文字里 url 已经含域名, 只算一条证据; 每种模式最多记一条, 否则一个网址
    被 url+domain 记两次, 单独就能凑够 ``ad_weak_need``。
    """
    found: list[str] = []
    seen: set[str] = set()
    for name, pattern, _weight in ads._PATTERNS:
        if name not in _SCREEN_PATTERNS:
            continue
        if name == "domain" and "url" in seen:
            continue
        match = pattern.search(text or "")
        if match:
            seen.add(name)
            found.append(f"{name}:{match.group(0)[:40]}")
    return found


def match_ad(texts: Sequence[str], cfg: ScreenConfig) -> tuple[bool, str]:
    """多帧 OCR 文本 → (是否广告, 命中项)。

    规则(与切片预检历史口径一致): 强词命中 1 个即判; 弱词需要 ``ad_weak_need``
    个**不同**词(单个「优惠」在正常内容里太常见)。网址/域名/邀请码这类高精度模式
    算一条弱证据 —— 单独一个网址不足以判广告, 但配上推广词就够了。

    参数:
        texts: 各帧 OCR 文本
        cfg: ``screen`` 段(只用到 ``ad_weak_need``)

    返回:
        (is_ad, 命中项; ``、`` 分隔, 无命中为空串)
    """
    merged = _normalize("\n".join(texts))
    if not merged:
        return False, ""
    strong = [word for word in ads.STRONG_WORDS if word.lower() in merged]
    patterns = _patterns("\n".join(texts))
    if strong:
        return True, "、".join(dict.fromkeys([*strong, *patterns]))
    weak = [word for word in ads.WEAK_WORDS if word.lower() in merged]
    evidence = list(dict.fromkeys([*weak, *patterns]))
    hits = "、".join(evidence)
    return len(evidence) >= max(1, int(cfg.ad_weak_need)), hits


def is_text_card(lines: Sequence[dict[str, Any]]) -> bool:
    """这一帧是否「只有居中文字」(片头/片尾演职员表、章节标题卡)。

    行框是 textfacts 契约里的左上角 + 宽高(归一化, y 向下), 这里换算成中心点:
      - 行数 ≥2: 每行都不宽于 ``CARD_LINE_MAX_WIDTH``, 中心落在画面中部
      - 行数 =1: 还要更严格(几乎正中), 否则一条普通字幕也会被判成字卡
    """
    if not lines:
        return False
    single = len(lines) == 1
    for line in lines:
        width = float(line.get("w") or 0.0)
        center_x = float(line.get("x") or 0.0) + width / 2.0
        center_y = float(line.get("y") or 0.0) + float(line.get("h") or 0.0) / 2.0
        if width > CARD_LINE_MAX_WIDTH:
            return False
        if not CARD_LINES_CENTER_Y[0] <= center_y <= CARD_LINES_CENTER_Y[1]:
            return False
        if not CARD_LINES_CENTER_X[0] <= center_x <= CARD_LINES_CENTER_X[1]:
            return False
        if single:
            if abs(center_x - 0.5) > CARD_SINGLE_CENTER_X:
                return False
            if not CARD_SINGLE_CENTER_Y[0] <= center_y <= CARD_SINGLE_CENTER_Y[1]:
                return False
    return True


def _is_subtitle_line(line: dict[str, Any], cfg: ScreenConfig) -> bool:
    """贴底 + 成句宽度 + 大致居中，才可能是字幕（排除衣服 logo、台标、角落水印）。"""
    width = float(line.get("w") or 0.0)
    if width < SUBTITLE_LINE_MIN_WIDTH:
        return False
    center_x = float(line.get("x") or 0.0) + width / 2.0
    if not SUBTITLE_LINE_CENTER_X[0] <= center_x <= SUBTITLE_LINE_CENTER_X[1]:
        return False
    center_y = float(line.get("y") or 0.0) + float(line.get("h") or 0.0) / 2.0
    return center_y >= float(cfg.subtitle_zone_top)


def frame_band(lines: Sequence[dict[str, Any]], cfg: ScreenConfig) -> float:
    """单帧的字幕带: 贴底字幕行里最靠上那条的顶边距画面底部的比例(0 = 没有字幕)。"""
    tops = [float(line.get("y") or 0.0) for line in lines if _is_subtitle_line(line, cfg)]
    if not tops:
        return 0.0
    return min(1.0, max(0.0, 1.0 - min(tops)))


def aggregate_band(bands: Sequence[float], cfg: ScreenConfig) -> float:
    """多帧的字幕带 → 单元的值。

    命中帧不足 ``subtitle_min_share`` 就当没有(偶尔一帧片名/地点条不值得裁画面);
    命中够多时取中位数, 避免某一帧误识别(底部招牌)把画面裁穿; 最后夹在
    ``[subtitle_min_crop, subtitle_max_crop]``。
    """
    if not bands:
        return 0.0
    hits = [band for band in bands if band > 0]
    if not hits or len(hits) < len(bands) * float(cfg.subtitle_min_share):
        return 0.0
    band = statistics.median(hits)
    if band < float(cfg.subtitle_min_crop):
        return 0.0
    return round(min(band, float(cfg.subtitle_max_crop)), 4)


def _text_level(text_lines: int, text_score: Optional[float], cfg: ScreenConfig) -> str:
    """文字量三档: 行数或像素占比任一过红线就是满屏(演职员表笔画细, 占比会低估)。"""
    if text_lines >= int(cfg.text_lines_dense):
        return "dense"
    if text_score is not None and text_score >= float(cfg.text_score_dense):
        return "dense"
    return "sparse" if text_lines > 0 else "none"


def _parse_frames(frames_json: str) -> Optional[list[dict[str, Any]]]:
    """``ocr_frames`` JSON → 帧列表; 坏数据/空返回 None。"""
    raw = (frames_json or "").strip()
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        log.warning("画面判定: ocr_frames 不是合法 JSON, 跳过")
        return None
    frames = data.get("frames") if isinstance(data, dict) else None
    if not isinstance(frames, list):
        return None
    return [frame for frame in frames if isinstance(frame, dict)]


def judge(
    frames_json: str,
    text_score: Optional[float],
    cfg: ScreenConfig,
    *,
    content: str = "",
) -> ScreenVerdict:
    """逐帧行框 → 四项判定。

    参数:
        frames_json: ``units.ocr_frames``(见 textfacts 契约)
        text_score: 单元的整幅文字像素占比(``UnitFeatures.text_score``), 参与文字量判定
        cfg: ``screen`` 段
        content: 单元的 content 分类(``UnitTags.content``); ``title_card`` 只当弱证据,
            且要求 ``text_lines > 0`` 才采信(有的标题卡只有一行大字, 几何会放过;
            但那个分类错得很多, 单独用会把大量实拍镜头判成字卡)

    返回:
        ScreenVerdict; 行框为空/坏 JSON 时 ``version == 0``(调用方不写库)
    """
    frames = _parse_frames(frames_json)
    if not frames:
        return ScreenVerdict()

    per_frame: list[list[dict[str, Any]]] = []
    for frame in frames:
        lines = frame.get("lines")
        per_frame.append([line for line in lines if isinstance(line, dict)] if isinstance(lines, list) else [])

    text_lines = max((len(lines) for lines in per_frame), default=0)
    card_frames = sum(1 for lines in per_frame if is_text_card(lines))
    # 几何是主判据; content='title_card' 只能当**弱证据**, 且必须 OCR 确实看到了字。
    # 原因(2026-12-06 全库实测): 788 条 title_card 里 624 条 OCR 行数为 0, 描述却是实拍
    # (「古老的石墙和木门」「公鸡在茅草屋上」) —— 那个 content 分类本身不可靠。
    # 不设 text_lines>0 这个闸门, 会有 747 条实拍镜头被当字卡跳过(genVideo 直接不选它们)。
    text_card = bool(
        (card_frames > 0 and card_frames >= len(per_frame) * float(cfg.card_min_share))
        or ((content or "") == "title_card" and text_lines > 0)
    )
    band = aggregate_band([frame_band(lines, cfg) for lines in per_frame], cfg)
    is_ad, hits = match_ad(["\n".join(str(line.get("text") or "") for line in lines)
                            for lines in per_frame], cfg)
    return ScreenVerdict(
        is_ad=is_ad,
        ad_hits=hits,
        text_card=bool(text_card),
        text_level=_text_level(text_lines, text_score, cfg),
        # 底部有字 + 行数像字幕才算；演职员表通常是 4 行以上整块文字。
        has_subtitle=bool(band > 0 and text_lines <= SUBTITLE_MAX_LINES),
        subtitle_band=band,
        text_lines=text_lines,
        version=int(cfg.version),
    )
