"""广告事件: 落库、单元映射、状态机与人工覆盖。

状态机::

    detected ──► needs_review ──► confirmed
        └──────────► rejected

规则:

- 机器重跑只清理 ``status_source='auto'`` 的事件; 人工判定(``status_source='user'``)
  的那一段既不重建也不改状态 —— 人工 override 永远优先。
- 事件与单元多对多(``event_units``), 便于一个广告跨多个镜头。
- 单元上的 ``广告`` / ``博彩广告`` 标签由事件派生(``source='ocr'``); ``rejected``
  的事件会把这些派生标签撤回。
- ``is_ad`` 不是列, 而是派生查询(排除 rejected)。
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

from .ads import AdCandidate
from .config import dimension_key
from .db import Database

log = logging.getLogger(__name__)

KIND_AD = "advertisement"
STATUSES = ("detected", "needs_review", "confirmed", "rejected")
TAG_AD = "广告"
TAG_GAMBLING = "博彩广告"
_MACHINE_SOURCES = ("ocr", "vlm")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _ratio(start: float, end: float, b0: float, b1: float) -> float:
    dur = max(1e-6, end - start)
    return _overlap(start, end, b0, b1) / dur


def _derived_tags(candidate_status: str, subtype: str) -> list[str]:
    if candidate_status == "rejected":
        return []
    tags = [TAG_AD]
    if subtype == "gambling":
        tags.append(TAG_GAMBLING)
    return tags


def save_candidates(
    db: Database,
    asset_id: int,
    candidates: Sequence[AdCandidate],
    *,
    detector: str = "ads.scan",
    model: str = "",
    model_version: str = "",
    min_clip_overlap: float = 0.3,
) -> list[int]:
    """把一次扫描结果写入 events/event_evidence/event_units, 并刷新派生标签。"""
    conn = db.conn
    existing = [
        dict(r)
        for r in conn.execute(
            "SELECT id, start, end, status, status_source FROM events "
            "WHERE asset_id = ? AND kind = ?",
            (asset_id, KIND_AD),
        )
    ]
    user_events = [e for e in existing if e.get("status_source") == "user"]

    # 机器事件整段重建(级联删证据/映射); 人工判定的保留
    conn.execute(
        "DELETE FROM events WHERE asset_id = ? AND kind = ? "
        "AND (status_source IS NULL OR status_source != 'user')",
        (asset_id, KIND_AD),
    )
    _clear_derived_tags(db, asset_id)

    now = _now()
    new_ids: list[int] = []
    for cand in candidates:
        if any(_ratio(cand.start, cand.end, e["start"], e["end"]) >= 0.5 for e in user_events):
            log.info("跳过与人工判定重叠的候选 %.1f-%.1fs", cand.start, cand.end)
            continue
        cur = conn.execute(
            """INSERT INTO events
               (asset_id, kind, start, end, subtype, status, status_source, confidence,
                score, keywords, detector, model, model_version, note, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                asset_id, KIND_AD, cand.start, cand.end, cand.subtype, cand.status, "auto",
                cand.confidence, cand.score, " ".join(cand.keywords), detector,
                model or cand.model, model_version,
                json.dumps(cand.review, ensure_ascii=False) if cand.review else "",
                now, now,
            ),
        )
        event_id = int(cur.lastrowid or 0)
        if not event_id:
            continue
        for ev in cand.evidence:
            conn.execute(
                "INSERT INTO event_evidence(event_id, t, source, text, score, frame_path) "
                "VALUES (?,?,?,?,?,?)",
                (event_id, ev.t, ev.source, ev.text, ev.score, ev.frame_path),
            )
        map_event_units(db, event_id, asset_id, cand.start, cand.end, min_clip_overlap)
        new_ids.append(event_id)

    conn.commit()
    # 统一按当前事件状态重建派生标签(机器事件 + 人工保留的事件一起)
    refresh_derived_tags(db, asset_id)
    return new_ids


def map_event_units(
    db: Database,
    event_id: int,
    asset_id: int,
    start: float,
    end: float,
    min_overlap: float = 0.3,
) -> int:
    """把事件映射到时间重叠足够的单元, 返回映射数。"""
    conn = db.conn
    rows = conn.execute(
        "SELECT id, start_time, end_time, duration FROM units "
        "WHERE asset_id = ? AND start_time < ? AND end_time > ?",
        (asset_id, end, start),
    ).fetchall()
    count = 0
    for row in rows:
        overlap = _overlap(start, end, float(row["start_time"]), float(row["end_time"]))
        if overlap <= 0:
            continue
        duration = float(row["duration"] or 0.0) or 1e-6
        if overlap < 1.0 and overlap / duration < min_overlap:
            continue
        conn.execute(
            "INSERT INTO event_units(event_id, unit_id, overlap) VALUES (?,?,?) "
            "ON CONFLICT(event_id, unit_id) DO UPDATE SET overlap = excluded.overlap",
            (event_id, int(row["id"]), round(overlap, 3)),
        )
        count += 1
    return count


def _clear_derived_tags(db: Database, asset_id: int) -> None:
    placeholders = ",".join("?" * len(_MACHINE_SOURCES))
    # 维度键按素材类型取(ADR 0008): 同名标签在不同维度是两条记录, 不能按名称全局删。
    row = db.conn.execute("SELECT kind FROM assets WHERE id = ?", (asset_id,)).fetchone()
    dim = dimension_key("事件", str(row["kind"]) if row else "video")
    db.conn.execute(
        f"DELETE FROM unit_tags WHERE source IN ({placeholders}) AND tag_id IN "
        "(SELECT id FROM tags WHERE dimension_key = ? AND name IN (?, ?)) AND unit_id IN "
        "(SELECT id FROM units WHERE asset_id = ?)",
        (*_MACHINE_SOURCES, dim, TAG_AD, TAG_GAMBLING, asset_id),
    )


def _apply_tags_for_event(db: Database, event_id: int) -> int:
    conn = db.conn
    row = conn.execute(
        "SELECT id, subtype, status, confidence FROM events WHERE id = ?", (event_id,)
    ).fetchone()
    if row is None:
        return 0
    tags = _derived_tags(row["status"] or "detected", row["subtype"] or "")
    if not tags:
        return 0
    unit_ids = [
        int(r["unit_id"])
        for r in conn.execute(
            "SELECT unit_id FROM event_units WHERE event_id = ?", (event_id,)
        )
    ]
    for unit_id in unit_ids:
        db.add_unit_tags(
            unit_id, tags, source="ocr", confidence=row["confidence"],
            status=row["status"] or "detected", sync=True,
        )
    return len(unit_ids)


def refresh_derived_tags(db: Database, asset_id: int) -> None:
    """按当前事件状态重建该资产的派生广告标签。"""
    _clear_derived_tags(db, asset_id)
    for r in db.conn.execute(
        "SELECT id FROM events WHERE asset_id = ? AND kind = ? "
        "AND (status IS NULL OR status != 'rejected')",
        (asset_id, KIND_AD),
    ):
        _apply_tags_for_event(db, int(r["id"]))
    db.commit()


def set_status(db: Database, event_id: int, status: str, note: str = "") -> Optional[dict[str, Any]]:
    """人工设置事件状态(标为 user 来源, 之后机器重跑不再覆盖)。"""
    if status not in STATUSES:
        raise ValueError(f"非法状态: {status} (可选 {', '.join(STATUSES)})")
    row = db.conn.execute(
        "SELECT asset_id FROM events WHERE id = ?", (event_id,)
    ).fetchone()
    if row is None:
        return None
    db.conn.execute(
        "UPDATE events SET status = ?, status_source = 'user', note = ?, updated_at = ? "
        "WHERE id = ?",
        (status, note, _now(), event_id),
    )
    db.commit()
    refresh_derived_tags(db, int(row["asset_id"]))
    return get_event(db, event_id)


def list_events(
    db: Database,
    asset_id: Optional[int] = None,
    status: Optional[str] = None,
    kind: str = KIND_AD,
) -> list[dict[str, Any]]:
    sql = """SELECT e.*, a.name AS asset_name,
                    (SELECT COUNT(*) FROM event_units eu WHERE eu.event_id = e.id) AS unit_count
               FROM events e JOIN assets a ON a.id = e.asset_id
              WHERE e.kind = ?"""
    params: list[Any] = [kind]
    if asset_id is not None:
        sql += " AND e.asset_id = ?"
        params.append(int(asset_id))
    if status:
        sql += " AND e.status = ?"
        params.append(status)
    sql += " ORDER BY e.asset_id, e.start"
    return [dict(r) for r in db.conn.execute(sql, params)]


def get_event(db: Database, event_id: int) -> Optional[dict[str, Any]]:
    row = db.conn.execute(
        """SELECT e.*, a.name AS asset_name
             FROM events e JOIN assets a ON a.id = e.asset_id
            WHERE e.id = ?""",
        (event_id,),
    ).fetchone()
    if row is None:
        return None
    return dict(row)


def event_evidence(db: Database, event_id: int) -> list[dict[str, Any]]:
    return [
        dict(r)
        for r in db.conn.execute(
            "SELECT * FROM event_evidence WHERE event_id = ? ORDER BY t", (event_id,)
        )
    ]


def event_units(db: Database, event_id: int) -> list[dict[str, Any]]:
    return [
        dict(r)
        for r in db.conn.execute(
            """SELECT eu.overlap, s.id AS unit_id, s.idx, s.start_time, s.end_time,
                      s.duration, s.description
                 FROM event_units eu JOIN units s ON s.id = eu.unit_id
                WHERE eu.event_id = ? ORDER BY s.start_time""",
            (event_id,),
        )
    ]


def ad_unit_ids(db: Database, asset_id: Optional[int] = None) -> set[int]:
    """``is_ad`` 派生视图: 落在非 rejected 事件区间内的单元。"""
    sql = """SELECT DISTINCT eu.unit_id FROM event_units eu
               JOIN events e ON e.id = eu.event_id
              WHERE e.kind = ? AND (e.status IS NULL OR e.status != 'rejected')"""
    params: list[Any] = [KIND_AD]
    if asset_id is not None:
        sql += " AND e.asset_id = ?"
        params.append(int(asset_id))
    return {int(r["unit_id"]) for r in db.conn.execute(sql, params)}


def delete_events(db: Database, asset_id: int) -> int:
    """清掉某资产的全部机器事件(人工判定的保留)。"""
    cur = db.conn.execute(
        "DELETE FROM events WHERE asset_id = ? AND kind = ? "
        "AND (status_source IS NULL OR status_source != 'user')",
        (asset_id, KIND_AD),
    )
    db.commit()
    refresh_derived_tags(db, asset_id)
    return int(cur.rowcount or 0)
