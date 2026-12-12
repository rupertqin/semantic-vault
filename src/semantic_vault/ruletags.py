"""规则字段 -> 独立维度标签(ADR 0009)。

``units.suggested_use``(规则推导的剪辑建议)与 ``units.audio``(音频用途分类)原来只是
units 表上的字符串, 标签页/筛选面板都看不到。这里把它们映射成**独立维度**:

- ``video.edit_use``   ← ``units.suggested_use``
- ``video.soundscape`` ← ``units.audio``

**不并入** ``video.visual_use``: 那个维度的词表来自 VLM(氛围空镜/人物素材/叙事镜头…),
合并会让「模型判定的用途」和「规则建议的用途」混成一条, 之后既不能分别评估, 也无法
知道一条标签是谁说的。要不要合并由 :func:`audit` 的数字决定(见 ``SUGGESTED_USE_MERGE``)。

``units.audio`` 只回答「这段有没有声音、是什么声音」(音轨/配乐/人声/音效/静音),
**不是**完整音频语义 —— 音乐风格/乐器/情绪仍在 CLAP 的音频维度里, 两者不重复。
"""
from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Iterable, Mapping, Optional

from .config import (
    EDIT_USE_CATEGORY, EDIT_USE_LABELS, SOUNDSCAPE_CATEGORY, SOUNDSCAPE_LABELS,
)
from .models import TagHit

log = logging.getLogger(__name__)

# suggested_use 是自由拼接的短语("空镜/一般素材"、"氛围空镜(配乐)"…), 这里按顺序匹配,
# **先匹配更具体的**: 「氛围空镜」要在「空镜」之前, 「静音片段」在「字幕」之前。
EDIT_USE_RULES: tuple[tuple[str, str], ...] = (
    ("氛围空镜", "配乐空镜"),
    ("空镜", "空镜素材"),
    ("标题", "标题卡"),
    ("字幕卡", "标题卡"),
    ("快切", "快切转场"),
    ("转场", "快切转场"),
    ("静音", "静音片段"),
    ("配音", "静音片段"),
    ("字幕", "带字幕镜头"),
    ("说明", "带字幕镜头"),
    ("一般素材", "一般素材"),
)

# units.audio -> 声音类型标签; unknown 不写(宁可缺, 不要假)。
SOUNDSCAPE_MAP: dict[str, str] = {
    "music": "有配乐",
    "mixed": "混合声",
    "speech": "有人声",
    "sfx": "音效",
    "ambience": "环境声",
    "silence": "静音",
    "no_audio": "无音轨",
}

# edit_use 标签 -> video.visual_use 标签(空 = 不合并)。
# 目前为空: VLM 词表与规则词表语义不同源, 审计(尤其空镜交集)没有证明二者可互换前
# 不做隐式合并。要合并时在审计报告里附上数字再改这里。
SUGGESTED_USE_MERGE: dict[str, str] = {}

_ROWS_SQL = """
SELECT u.id AS id, u.suggested_use AS suggested_use, u.audio AS audio
  FROM units u JOIN assets a ON a.id = u.asset_id
 WHERE a.kind = 'video'
"""

_EMPTY_MIRROR_SQL = """
SELECT COUNT(*) FROM units u JOIN assets a ON a.id = u.asset_id
 WHERE a.kind = 'video' AND COALESCE(u.suggested_use, '') LIKE '%空镜%'
   AND EXISTS (
       SELECT 1 FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id
        WHERE ut.unit_id = u.id AND t.dimension_key = 'video.shot_scale'
          AND t.name = '空镜')
"""

_EMPTY_SUGGESTED_SQL = """
SELECT COUNT(*) FROM units u JOIN assets a ON a.id = u.asset_id
 WHERE a.kind = 'video' AND COALESCE(u.suggested_use, '') LIKE '%空镜%'
"""

_EMPTY_SHOT_SQL = """
SELECT COUNT(*) FROM units u JOIN assets a ON a.id = u.asset_id
 WHERE a.kind = 'video' AND EXISTS (
       SELECT 1 FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id
        WHERE ut.unit_id = u.id AND t.dimension_key = 'video.shot_scale'
          AND t.name = '空镜')
"""

# 只查视频: 图片单元的 audio 固定是 'unknown'(没有音轨概念), 混进来会全是假不一致。
_NO_TRACK_MISMATCH_SQL = """
SELECT COUNT(*) FROM units u JOIN assets a ON a.id = u.asset_id
 WHERE a.kind = 'video' AND u.audio = 'no_audio' AND a.has_audio = 1
"""

_TRACK_MISSING_SQL = """
SELECT COUNT(*) FROM units u JOIN assets a ON a.id = u.asset_id
 WHERE a.kind = 'video' AND u.audio IS NOT NULL AND u.audio != 'no_audio'
   AND a.has_audio = 0
"""


def edit_use_label(suggested_use: Optional[str]) -> str:
    """``units.suggested_use`` -> 封闭词表里的一个标签(匹配不到归「其他建议」)。"""
    text = str(suggested_use or "").strip()
    if not text:
        return ""
    for pattern, label in EDIT_USE_RULES:
        if pattern in text:
            return label
    return "其他建议"


def soundscape_label(audio: Optional[str]) -> str:
    """``units.audio`` -> 声音类型标签; 未知取值返回空串(不写标签)。"""
    return SOUNDSCAPE_MAP.get(str(audio or "").strip(), "")


def rule_hits(suggested_use: Optional[str], audio: Optional[str]) -> list[TagHit]:
    """一个视频单元应有的规则标签(两个维度各 0~1 条)。"""
    hits: list[TagHit] = []
    usage = edit_use_label(suggested_use)
    if usage in EDIT_USE_LABELS:
        hits.append(TagHit(name=usage, source="rule", category=EDIT_USE_CATEGORY))
    sound = soundscape_label(audio)
    if sound in SOUNDSCAPE_LABELS:
        hits.append(TagHit(name=sound, source="rule", category=SOUNDSCAPE_CATEGORY))
    return hits


def _rows(conn: Any) -> list[dict[str, Any]]:
    return [dict(r) for r in conn.execute(_ROWS_SQL)]


def audit(conn: Any) -> dict[str, Any]:
    """规则字段审计(只读): 分布 + 与已有维度的交集 + 音轨一致性。

    先审计再映射 —— 特别是 ``suggested_use`` 含「空镜」与 ``景别=空镜`` 的重合率:
    重合高说明两个维度在描述同一件事, 那时合并才有讨论价值。
    """
    rows = _rows(conn)
    use_counts = Counter(str(r["suggested_use"] or "(空)") for r in rows)
    edit_counts = Counter(
        label for label in (edit_use_label(r["suggested_use"]) for r in rows) if label
    )
    audio_counts = Counter(str(r["audio"] or "(空)") for r in rows)
    sound_counts = Counter(
        label for label in (soundscape_label(r["audio"]) for r in rows) if label
    )
    suggested_empty = int(conn.execute(_EMPTY_SUGGESTED_SQL).fetchone()[0])
    shot_empty = int(conn.execute(_EMPTY_SHOT_SQL).fetchone()[0])
    both = int(conn.execute(_EMPTY_MIRROR_SQL).fetchone()[0])
    denom = min(suggested_empty, shot_empty)
    return {
        "units": len(rows),
        "suggested_use": dict(use_counts.most_common()),
        "edit_use": dict(edit_counts.most_common()),
        "audio": dict(audio_counts.most_common()),
        "soundscape": dict(sound_counts.most_common()),
        "empty_mirror": {
            "suggested_empty": suggested_empty,
            "shot_empty": shot_empty,
            "both": both,
            # 两个方向都要看: 规则侧空镜极多, 只看「交集/较小值」会误判成高度一致
            "of_suggested": (both / suggested_empty) if suggested_empty else 0.0,
            "of_shot": (both / shot_empty) if shot_empty else 0.0,
            "overlap": (both / denom) if denom else 0.0,
        },
        "audio_mismatch": {
            "no_audio_but_asset_has_track": int(conn.execute(_NO_TRACK_MISMATCH_SQL).fetchone()[0]),
            "audio_but_asset_no_track": int(conn.execute(_TRACK_MISSING_SQL).fetchone()[0]),
        },
        "unmapped": sorted(
            {str(r["suggested_use"]) for r in rows
             if edit_use_label(r["suggested_use"]) == "其他建议"}
        ),
    }


def _merge_advice(mirror: Mapping[str, Any]) -> str:
    """按交集数字给结论: 只有**两个方向**都高度重合才建议合并。

    只看「交集 / 较小值」会误导: 规则侧「空镜」是极宽的口径(数千条), VLM 侧很少,
    交集占 VLM 侧六成、占规则侧不到 1% —— 说明规则不能替代 VLM 判断, 应保持独立。
    """
    of_suggested = float(mirror.get("of_suggested") or 0.0)
    of_shot = float(mirror.get("of_shot") or 0.0)
    merged = len(SUGGESTED_USE_MERGE)
    if min(of_suggested, of_shot) >= 0.6 and int(mirror.get("both") or 0) >= 20:
        return (
            f"两个方向都重合(规则侧 {100.0 * of_suggested:.1f}%, VLM 侧 "
            f"{100.0 * of_shot:.1f}%)-> 很可能在说同一件事, 可以考虑在 "
            f"``SUGGESTED_USE_MERGE`` 里显式合并(当前 {merged} 条)。"
        )
    return (
        f"单向重合(规则侧 {100.0 * of_suggested:.1f}%, VLM 侧 {100.0 * of_shot:.1f}%)"
        f"-> 两个维度不是同一件事, **保持独立**; 只有审计数字支持时才在 "
        f"``SUGGESTED_USE_MERGE`` 里合并(当前 {merged} 条)。"
    )


def format_audit(report: Mapping[str, Any]) -> str:
    """审计报告(Markdown, 直接打印或落盘)。"""
    mirror = report["empty_mirror"]
    lines = [
        "# 规则字段审计(tag-audit)",
        "",
        f"- 视频单元: {report['units']} 条",
        "",
        "## 1. units.suggested_use 分布",
        "",
        "| suggested_use | 条数 | -> edit_use |",
        "|---|---|---|",
    ]
    for value, count in report["suggested_use"].items():
        lines.append(f"| {value} | {count} | {edit_use_label(value)} |")
    lines += [
        "",
        "映射后分布(封闭词表): " + ", ".join(
            f"{k} {v}" for k, v in report["edit_use"].items()
        ),
        "",
        "## 2. 空镜交集(VLM 景别 vs 规则建议)",
        "",
        f"- 建议含「空镜」: {mirror['suggested_empty']} 条",
        f"- 景别=空镜(VLM): {mirror['shot_empty']} 条",
        f"- 两者同时满足: {mirror['both']} 条"
        f"(占规则侧 {100.0 * mirror.get('of_suggested', 0.0):.1f}%, "
        f"占 VLM 侧 {100.0 * mirror.get('of_shot', 0.0):.1f}%)",
        "",
        _merge_advice(mirror),
        "",
        "## 3. units.audio 分布",
        "",
        "| units.audio | 条数 | -> 声音类型 |",
        "|---|---|---|",
    ]
    for value, count in report["audio"].items():
        lines.append(f"| {value} | {count} | {soundscape_label(value) or '—(不写)'} |")
    lines += [
        "",
        "映射后分布: " + ", ".join(f"{k} {v}" for k, v in report["soundscape"].items()),
        "",
        "## 4. 音轨一致性",
        "",
        f"- 标为 no_audio 但资产有音轨: {report['audio_mismatch']['no_audio_but_asset_has_track']} 条",
        f"- 标了音频类型但资产无音轨: {report['audio_mismatch']['audio_but_asset_no_track']} 条",
        "",
    ]
    if report["unmapped"]:
        lines += [
            "## 5. 未映射的 suggested_use(归入「其他建议」)",
            "",
            *[f"- {value}" for value in report["unmapped"]],
            "",
        ]
    return "\n".join(lines)


def plan(conn: Any) -> dict[str, Any]:
    """只算不写: 每个维度的标签会打到多少单元(只读连接即可跑)。"""
    rows = _rows(conn)
    counts: Counter = Counter()
    for row in rows:
        for hit in merge_overlaps(rule_hits(row["suggested_use"], row["audio"])):
            counts[f"{hit.category}:{hit.name}"] += 1
    return {"units": len(rows), "counts": dict(counts)}


def apply(db: Any, *, commit: bool = False, batch: int = 500) -> dict[str, Any]:
    """把规则映射写成 ``source='rule'`` 的标签(幂等: 每单元整体替换)。

    ``commit=False`` 只算计划不写库(默认), 避免顺手污染生产库; 只读场景请用
    :func:`plan`(不需要构造 ``Database``, 也就不会跑 schema 迁移)。
    """
    if not commit:
        return {**plan(db.conn), "written": 0}
    rows = _rows(db.conn)
    counts: Counter = Counter()
    written = 0
    for row in rows:
        hits = merge_overlaps(rule_hits(row["suggested_use"], row["audio"]))
        for hit in hits:
            counts[f"{hit.category}:{hit.name}"] += 1
        db.replace_tags_by_source(int(row["id"]), "rule", hits, sync=False)
        written += 1
        if written % max(1, batch) == 0:
            db.commit()
    db.commit()
    # 标签参与 FTS 的 tags_text: 批量写完后统一重建一次, 比每条 sync 便宜得多
    db.reindex_search()
    return {"units": len(rows), "written": written, "counts": dict(counts)}


def merge_overlaps(hits: Iterable[TagHit]) -> list[TagHit]:
    """按 ``SUGGESTED_USE_MERGE`` 把 edit_use 标签并成 visual_use 候选(默认不合并)。

    保留成函数是为了让「要不要合并」只有一个落点: 将来审计给了数字, 改常量即可,
    调用方不用改。
    """
    out: list[TagHit] = []
    for hit in hits:
        target = SUGGESTED_USE_MERGE.get(hit.name) if hit.category == EDIT_USE_CATEGORY else None
        if target:
            out.append(TagHit(name=target, source=hit.source, category="用途"))
        else:
            out.append(hit)
    return out
