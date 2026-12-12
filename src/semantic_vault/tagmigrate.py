"""标签维度命名空间迁移(ADR 0008)。

做三件事, 一次性完成:

1. ``tags`` 增加 ``dimension_key``(``{media_scope}.{dimension}``), 唯一约束从
   ``UNIQUE(name)`` 改成 ``UNIQUE(dimension_key, name)`` —— 同名标签可以存在于
   不同维度(视频「用途:氛围空镜」与音频「用途:背景音乐」互不相干)。
2. 按现有用法**拆分**跨媒体的标签: 「温馨」同时被视频和音频单元用过, 迁移后是
   ``video.emotion`` 与 ``audio.emotion`` 两行, 各自的 unit_tags 指向自己那行。
   原 tag id 留给用量最大的那个维度, 其余维度新建 id, 不改变人工标注。
3. ``unit_tags`` 增加 ``support_count`` / ``frame_count``(多帧证据), 并重建带
   CHECK 的约束。

迁移全程在一个事务里, 失败回滚; 迁移前用 sqlite backup API 落一份副本。
"""

from __future__ import annotations

import logging
import sqlite3
import time
from typing import Any, Optional

from .config import dimension_key

log = logging.getLogger(__name__)

TAGS_SCHEMA = """
CREATE TABLE {table} (
    id            INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    category      TEXT,
    dimension_key TEXT NOT NULL DEFAULT '',
    UNIQUE(dimension_key, name)
)
"""

UNIT_TAGS_SCHEMA = """
CREATE TABLE {table} (
    unit_id       INTEGER NOT NULL REFERENCES units(id) ON DELETE CASCADE,
    tag_id        INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    source        TEXT,
    score         REAL,
    confidence    REAL,
    model_name    TEXT,
    model_version TEXT,
    status        TEXT,
    support_count INTEGER,
    frame_count   INTEGER,
    PRIMARY KEY (unit_id, tag_id),
    CHECK (
        support_count IS NULL
        OR frame_count IS NULL
        OR (support_count >= 0 AND frame_count >= support_count)
    )
)
"""

_KIND_ORDER = {"video": 0, "image": 1, "audio": 2}


def needs_migration(conn: sqlite3.Connection) -> bool:
    """是否还需要迁移: 缺列 / 缺 CHECK / 有维度键为空的行。"""
    tag_cols = {row[1] for row in conn.execute("PRAGMA table_info(tags)")}
    if "dimension_key" not in tag_cols:
        return True

    unit_tag_cols = {row[1] for row in conn.execute("PRAGMA table_info(unit_tags)")}
    if not {"support_count", "frame_count"} <= unit_tag_cols:
        return True
    ut_sql = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='unit_tags'"
    ).fetchone()
    if "CHECK" not in (ut_sql[0] if ut_sql else ""):
        return True

    empty = conn.execute(
        "SELECT COUNT(*) FROM tags WHERE dimension_key IS NULL OR dimension_key = ''"
    ).fetchone()[0]
    return bool(empty)


def backup(conn: sqlite3.Connection, db_path: str) -> Optional[str]:
    """迁移前落一份库副本(用 backup API, WAL 下也是完整一致的快照)。"""
    if not db_path or db_path == ":memory:":
        return None
    target = f"{db_path}.tagdim-{time.strftime('%Y%m%d-%H%M%S')}.bak"
    try:
        dst = sqlite3.connect(target)
        try:
            conn.backup(dst)
        finally:
            dst.close()
        log.info("标签维度迁移: 已备份到 %s", target)
        return target
    except sqlite3.Error as exc:  # pragma: no cover - 磁盘满/权限
        log.warning("标签维度迁移: 备份失败(%s), 继续在事务内迁移", exc)
        return None


def _tag_usage(conn: sqlite3.Connection) -> dict[int, dict[str, int]]:
    rows = conn.execute(
        """
        SELECT ut.tag_id AS tag_id, a.kind AS kind, COUNT(*) AS n
          FROM unit_tags ut
          JOIN units u ON u.id = ut.unit_id
          JOIN assets a ON a.id = u.asset_id
         GROUP BY ut.tag_id, a.kind
        """
    ).fetchall()
    usage: dict[int, dict[str, int]] = {}
    for tag_id, kind, n in rows:
        usage.setdefault(int(tag_id), {})[str(kind)] = int(n)
    return usage


def _plan(
    tags: list[tuple[int, str, str]],
    usage: dict[int, dict[str, int]],
    preset: Optional[dict[str, str]] = None,
) -> tuple[list[tuple[int, str, str, str]], dict[tuple[int, str], int], list[str]]:
    """算出迁移后的标签行与「旧 tag × kind -> 新 tag」的重指映射。

    ``preset`` 是「名称 -> 预置维度键」: 没被任何单元用过的预置标签(节奏/质感等)
    没有用法可推断, 必须落在它真正所属的维度上, 否则会漏到 ``video.other``。
    """
    preset = preset or {}
    next_id = max((t[0] for t in tags), default=0) + 1
    planned: list[tuple[int, str, str, str]] = []
    moves: dict[tuple[int, str], int] = {}
    unmapped: list[str] = []
    created: dict[tuple[str, str], int] = {}

    for tag_id, name, category in tags:
        kinds = usage.get(tag_id, {})
        if not kinds:
            dim = preset.get(name) or dimension_key(category, "video")
            planned.append((tag_id, name, category, dim))
            created[(dim, name)] = tag_id
            continue

        ordered = sorted(kinds.items(), key=lambda kv: (-kv[1], _KIND_ORDER.get(kv[0], 9)))
        dims: list[tuple[str, str]] = []
        for kind, _ in ordered:
            dim = dimension_key(category, kind)
            if dim.endswith(".other") and category not in ("", "其他"):
                if name not in unmapped:
                    unmapped.append(name)
            if dim not in [d for d, _ in dims]:
                dims.append((dim, kind))

        primary_dim = dims[0][0]
        planned.append((tag_id, name, category, primary_dim))
        created[(primary_dim, name)] = tag_id
        for dim, kind in dims[1:]:
            key = (dim, name)
            if key not in created:
                created[key] = next_id
                planned.append((next_id, name, category, dim))
                next_id += 1
            moves[(tag_id, kind)] = created[key]
    return planned, moves, unmapped


def migrate(
    conn: sqlite3.Connection,
    db_path: str = "",
    preset: Optional[dict[str, str]] = None,
) -> Optional[dict[str, Any]]:
    """执行迁移; 无需迁移时返回 None。"""
    if not needs_migration(conn):
        return None

    backup(conn, db_path)
    tags_rows = [
        (int(r[0]), str(r[1]), str(r[2] or ""))
        for r in conn.execute("SELECT id, name, category FROM tags ORDER BY id")
    ]
    usage = _tag_usage(conn)
    planned, moves, unmapped = _plan(tags_rows, usage, preset)

    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        conn.execute("BEGIN")
        conn.execute("DROP TABLE IF EXISTS tags_migrating")
        conn.execute("DROP TABLE IF EXISTS unit_tags_migrating")
        conn.execute(TAGS_SCHEMA.format(table="tags_migrating"))
        conn.executemany(
            "INSERT INTO tags_migrating(id, name, category, dimension_key) VALUES (?, ?, ?, ?)",
            planned,
        )
        conn.execute(UNIT_TAGS_SCHEMA.format(table="unit_tags_migrating"))
        rows = conn.execute(
            """
            SELECT ut.unit_id, ut.tag_id, ut.source, ut.score, ut.confidence,
                   ut.model_name, ut.model_version, ut.status, a.kind
              FROM unit_tags ut
              JOIN units u ON u.id = ut.unit_id
              JOIN assets a ON a.id = u.asset_id
            """
        ).fetchall()
        moved = 0
        payload = []
        for unit_id, tag_id, source, score, confidence, model_name, model_version, status, kind in rows:
            new_tag = moves.get((int(tag_id), str(kind)))
            if new_tag is not None:
                moved += 1
            payload.append(
                (
                    unit_id, new_tag if new_tag is not None else tag_id, source, score,
                    confidence, model_name, model_version, status,
                )
            )
        conn.executemany(
            "INSERT INTO unit_tags_migrating"
            "(unit_id, tag_id, source, score, confidence, model_name, model_version, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            payload,
        )
        conn.execute("DROP TABLE unit_tags")
        conn.execute("ALTER TABLE unit_tags_migrating RENAME TO unit_tags")
        conn.execute("DROP TABLE tags")
        conn.execute("ALTER TABLE tags_migrating RENAME TO tags")
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        conn.execute("PRAGMA foreign_keys = ON")
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON")

    verify(conn)
    stats = {
        "tags": len(planned),
        "split_tags": len(planned) - len(tags_rows),
        "rows_moved": moved,
        "unmapped": unmapped,
    }
    log.info(
        "标签维度迁移完成: %d 个标签(%d 个跨维度拆分, %d 条标注重指)",
        stats["tags"], stats["split_tags"], stats["rows_moved"],
    )
    if unmapped:
        log.warning(
            "标签维度迁移: %d 个标签的类别不在词表常量里, 已归入 .other: %s",
            len(unmapped), ", ".join(unmapped[:12]),
        )
    return stats


def verify(conn: sqlite3.Connection) -> None:
    """迁移后自检: 不允许空维度键; 同一维度内重名由 UNIQUE 保证。"""
    bad = conn.execute(
        "SELECT COUNT(*) FROM tags WHERE dimension_key IS NULL OR dimension_key = ''"
    ).fetchone()[0]
    if bad:
        raise RuntimeError(f"标签迁移失败: {bad} 个标签没有 dimension_key")
    split = conn.execute(
        "SELECT COUNT(*) FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id "
        "JOIN units u ON u.id = ut.unit_id JOIN assets a ON a.id = u.asset_id "
        "WHERE t.dimension_key NOT LIKE a.kind || '.%'"
    ).fetchone()[0]
    if split:
        raise RuntimeError(f"标签迁移失败: {split} 条标注的维度与素材类型不符")
