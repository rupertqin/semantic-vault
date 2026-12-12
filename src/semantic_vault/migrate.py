"""旧库迁移: 把历史表名原地改到当前模型(assets/units/unit_tags/embeddings)。

支持两代旧库, 都是一步到位改到当前名:

- 第 1 代(只有视频概念): ``videos / scenes / scene_tags / event_clips``
- 第 2 代(多模态, 带 ``media_`` 前缀): ``media_assets / media_units / media_unit_tags``

设计要点:

- **幂等**: 只在旧表存在且新表不存在时改名; 已迁移过的库直接跳过。
- **保主键**: 用 ``ALTER TABLE ... RENAME TO / RENAME COLUMN`` 原地改,
  不重建表、不拷贝行, 因此 asset/unit/tag/event 的 id 全部不变,
  事件映射与人工标注天然跟随。
- **先备份**: 迁移前把数据库文件复制成 ``<path>.bak-<时间戳>``。
- **单事务**: 任一步失败则整体回滚, 库结构与数据保持原样。
- **重建索引与 FTS**: 旧索引名(含表名)与新 FTS 列名不兼容, 直接删掉;
  FTS 由 :meth:`Database.reindex_search` 在迁移后全量重建。
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import sqlite3
from datetime import datetime
from typing import Optional

log = logging.getLogger(__name__)

# 每一代旧库的表改名清单(顺序即依赖顺序: 先父表后子表)。
# 两代不会同时出现; 同时出现说明上次迁移中断, 直接报错让人从 .bak 恢复。
_GENERATIONS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "第 1 代(videos/scenes)",
        [
            ("videos", "assets"),
            ("scenes", "units"),
            ("scene_tags", "unit_tags"),
            ("event_clips", "event_units"),
        ],
    ),
    (
        "第 2 代(media_ 前缀)",
        [
            ("media_assets", "assets"),
            ("media_units", "units"),
            ("media_unit_tags", "unit_tags"),
            ("unit_embeddings", "embeddings"),
        ],
    ),
]

# 第 1 代旧库的列改名(第 2 代已经是新列名, 不需要)
_COLUMN_RENAMES: list[tuple[str, str, str]] = [
    ("units", "video_id", "asset_id"),
    ("units", "start", "start_time"),
    ("units", "end", "end_time"),
    ("events", "video_id", "asset_id"),
    ("event_units", "scene_id", "unit_id"),
    ("unit_tags", "scene_id", "unit_id"),
]

# 旧库的索引/FTS 名(改名后不再匹配, 删除后按新 SCHEMA 重建)
_DROP_INDEXES = (
    "idx_scenes_video",
    "idx_scene_tags_tag",
    "idx_events_video",
    "idx_event_clips_scene",
)
_DROP_TABLES = ("scenes_fts", "media_units_fts")


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {
        str(r[0])
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")
    }


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})")}


def _count(conn: sqlite3.Connection, table: str) -> int:
    row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
    return int(row[0]) if row else 0


def _id_set(conn: sqlite3.Connection, table: str) -> Optional[set[int]]:
    """表的主键集合(复合主键的关联表没有 id 列, 返回 None 只比行数)。"""
    if "id" not in _columns(conn, table):
        return None
    return {int(r[0]) for r in conn.execute(f"SELECT id FROM {table}")}


def _snapshot(conn: sqlite3.Connection, tables: list[str]) -> dict[str, tuple[int, Optional[set[int]]]]:
    return {t: (_count(conn, t), _id_set(conn, t)) for t in tables if t in _tables(conn)}


def _backup(conn: sqlite3.Connection, db_path: str) -> str:
    """用 SQLite 在线备份 API 复制数据库(连接已就绪、无未提交事务)。"""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_path = f"{db_path}.bak-{stamp}"
    try:
        dst = sqlite3.connect(backup_path)
        try:
            conn.backup(dst)
        finally:
            dst.close()
    except sqlite3.Error:  # pragma: no cover - 极少数文件系统场景
        log.warning("在线备份失败, 改用文件拷贝: %s", backup_path)
        shutil.copy2(db_path, backup_path)
    return backup_path


def _pick_generation(existing: set[str]) -> Optional[tuple[str, list[tuple[str, str]]]]:
    """判断库属于哪一代旧结构; 已经是新结构返回 None。"""
    matched = [
        (label, renames)
        for label, renames in _GENERATIONS
        if {old for old, _ in renames} & existing
    ]
    if not matched:
        return None
    if len(matched) > 1:
        labels = ", ".join(label for label, _ in matched)
        raise RuntimeError(
            f"检测到多代旧表并存({labels}), 可能上次迁移中断。"
            "请从数据库旁的 .bak-<时间戳> 恢复后重试。"
        )
    return matched[0]


# 图片单元没有时间轴: 这三列在旧库里是 NOT NULL, 必须放宽成可空
_NULLABLE_TIME_COLUMNS = ("start_time", "end_time", "duration")


def _unit_time_columns_not_null(conn: sqlite3.Connection) -> list[str]:
    """返回 ``units`` 中仍被声明为 NOT NULL 的时间列(需要重建表才能改)。"""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='units'"
    ).fetchone()
    sql = (row[0] if row else "") or ""
    return [
        c for c in _NULLABLE_TIME_COLUMNS
        if re.search(rf"\b{c}\b\s+REAL\s+NOT NULL", sql, flags=re.IGNORECASE)
    ]


def _relax_unit_time_columns(conn: sqlite3.Connection) -> None:
    """旧库的 ``start/end/duration`` 是 ``NOT NULL``, 图片单元需要 NULL -> 重建表。

    做法: 建新表(同名 DDL, 去掉这几列的 NOT NULL) -> 拷贝数据 -> 删旧表 -> 改名。
    子表的外键约束里写的是 ``units``(不是临时名), 改名后自动重新指向新表。
    调用方必须已 ``PRAGMA foreign_keys = OFF``, 否则 DROP TABLE 会触发子表级联删除。
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='units'"
    ).fetchone()
    sql = (row[0] if row else "") or ""
    if not _unit_time_columns_not_null(conn):
        return
    # 改名后的 DDL 可能是 CREATE TABLE "units"(带引号); 注意别匹配到 units_new
    new_sql, count = re.subn(
        r'CREATE TABLE\s+"?units"?(?![\w"])', "CREATE TABLE units_new", sql,
        count=1, flags=re.IGNORECASE,
    )
    if not count:
        return
    relaxed = new_sql
    for column in _NULLABLE_TIME_COLUMNS:
        relaxed = re.sub(
            rf"\b{column}\b\s+REAL\s+NOT NULL", f"{column} REAL", relaxed,
            flags=re.IGNORECASE,
        )
    if relaxed == new_sql:
        return
    new_sql = relaxed
    columns = [r[1] for r in conn.execute("PRAGMA table_info(units)")]
    collist = ", ".join(columns)
    conn.execute(new_sql)
    conn.execute(f"INSERT INTO units_new ({collist}) SELECT {collist} FROM units")
    conn.execute("DROP TABLE units")
    conn.execute("ALTER TABLE units_new RENAME TO units")
    log.info("已放宽 units.start_time/end_time 的 NOT NULL 约束(图片单元需要 NULL)")


def _merge_stray_embeddings(conn: sqlite3.Connection) -> bool:
    """兜底: 主表已改名但残留 ``unit_embeddings`` 的库, 合并到 ``embeddings``。

    ``CREATE TABLE IF NOT EXISTS embeddings`` 会先建出空表, 于是旧表被留在旁边;
    这里把数据并进去再删旧表(同主键取先到的行), 避免向量悄悄躺着没人用。
    """
    if "unit_embeddings" not in _tables(conn):
        return False
    if "embeddings" not in _tables(conn):
        conn.execute("ALTER TABLE unit_embeddings RENAME TO embeddings")
        conn.commit()
        log.info("残留的 unit_embeddings 已改名为 embeddings")
        return True
    moved = conn.execute(
        "INSERT OR IGNORE INTO embeddings SELECT * FROM unit_embeddings"
    ).rowcount
    conn.execute("DROP TABLE unit_embeddings")
    conn.commit()
    log.info("残留的 unit_embeddings 已合并进 embeddings(%d 行)并删除旧表", moved)
    return True


def migrate_legacy(conn: sqlite3.Connection, db_path: str) -> bool:
    """把旧库原地迁移到当前表名; 返回是否发生了迁移。

    旧库指含 ``videos/scenes`` 或 ``media_assets/media_units`` 的库。
    已经是当前结构的库返回 False。
    """
    if db_path == ":memory:" or not os.path.exists(db_path):
        return False
    patched = _merge_stray_embeddings(conn)
    existing = _tables(conn)
    picked = _pick_generation(existing)
    # 已迁移过的库也可能还带着旧 NOT NULL 约束(图片单元需要 NULL), 每打开一次都要查
    need_relax = bool(_unit_time_columns_not_null(conn))
    if picked is None:
        label, renames, first_gen = "列约束修补", [], False
    else:
        label, renames = picked
        first_gen = label.startswith("第 1 代")
        # 已经被上面补丁处理掉(或本来就已改名)的表不再参与本轮改名
        renames = [(old, new) for old, new in renames if old in existing]
    if not renames and not need_relax:
        return patched

    conflicts = {new for _, new in renames} & existing
    if conflicts:
        raise RuntimeError(
            f"检测到新旧表并存({', '.join(sorted(conflicts))}), 可能上次迁移中断。"
            "请从数据库旁的 .bak-<时间戳> 恢复后重试。"
        )

    backup_path = _backup(conn, db_path)
    if renames:
        log.info("检测到旧库结构(%s), 迁移前已备份: %s", label, backup_path)
    else:
        log.info("units 时间列仍为 NOT NULL, 放宽前已备份: %s", backup_path)

    # 放宽列会重建 units 表, 行数/主键也一并校验(改名已覆盖 units 时不重复加)
    checks = list(renames)
    if need_relax and not any(new == "units" for _, new in renames):
        checks.append(("units", "units"))

    before = _snapshot(conn, [old for old, _ in checks])
    conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        conn.execute("BEGIN")
        for old, new in renames:
            conn.execute(f"ALTER TABLE {old} RENAME TO {new}")
        if first_gen:
            # 第 1 代的列名(video_id/start/end/scene_id)要一并改掉
            for table, old_col, new_col in _COLUMN_RENAMES:
                if table not in _tables(conn) or old_col not in _columns(conn, table):
                    continue
                conn.execute(f"ALTER TABLE {table} RENAME COLUMN {old_col} TO {new_col}")
        for name in _DROP_INDEXES:
            conn.execute(f"DROP INDEX IF EXISTS {name}")
        for name in _DROP_TABLES:
            conn.execute(f"DROP TABLE IF EXISTS {name}")
        _relax_unit_time_columns(conn)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON")

    # 校验: 行数与主键集合都不变(改名/改列/重建表都不应丢数据, 也不能重排主键)
    after = _snapshot(conn, [new for _, new in checks])
    for old, new in checks:
        if old not in before:
            continue
        if new not in after:
            raise RuntimeError(
                f"迁移校验失败: {old} 迁移后找不到 {new}; 请从 {backup_path} 恢复"
            )
        cnt_before, ids_before = before[old]
        cnt_after, ids_after = after[new]
        if cnt_after != cnt_before:
            raise RuntimeError(
                f"迁移校验失败: {old}({cnt_before} 行) -> {new}({cnt_after} 行); "
                f"请从 {backup_path} 恢复"
            )
        if ids_before is not None and ids_before != ids_after:
            lost = sorted(ids_before - (ids_after or set()))[:5]
            raise RuntimeError(
                f"迁移校验失败: {new} 主键集合变化(丢失 {lost} 等); "
                f"请从 {backup_path} 恢复"
            )
    log.info(
        "旧库迁移完成: %s; 主键与人工标注保留",
        ", ".join(f"{o}->{n}({before[o][0]})" for o, n in checks if o in before),
    )
    return True
