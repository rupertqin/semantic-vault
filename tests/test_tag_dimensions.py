"""标签维度命名空间迁移(ADR 0008)。

覆盖:
- 新库: 维度键、UNIQUE(dimension_key, name)、图片维度复用
- 旧库迁移: 跨媒体标签拆分、原 id 保留、标注不丢、幂等
- 多帧证据 CHECK 约束
"""
import glob
import os
import sqlite3

import pytest

from semantic_video.db import Database
from semantic_video.models import TagHit

# 迁移前的结构: tags 只有 name UNIQUE + 单个 category; unit_tags 没有多帧证据列
LEGACY_SCHEMA = """
CREATE TABLE assets (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL, name TEXT NOT NULL, kind TEXT
);
CREATE TABLE units (
    id INTEGER PRIMARY KEY, asset_id INTEGER NOT NULL REFERENCES assets(id), idx INTEGER
);
CREATE TABLE tags (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, category TEXT
);
CREATE TABLE unit_tags (
    unit_id INTEGER NOT NULL REFERENCES units(id) ON DELETE CASCADE,
    tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    source TEXT, score REAL, confidence REAL,
    model_name TEXT, model_version TEXT, status TEXT,
    PRIMARY KEY (unit_id, tag_id)
);
"""


def _legacy_db(path: str) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(LEGACY_SCHEMA)
    conn.executemany(
        "INSERT INTO assets(id, path, name, kind) VALUES (?, ?, ?, ?)",
        [(1, "/v.mp4", "v.mp4", "video"), (2, "/i.jpg", "i.jpg", "image"),
         (3, "/a.m4a", "a.m4a", "audio")],
    )
    conn.executemany("INSERT INTO units(id, asset_id) VALUES (?, ?)", [(1, 1), (2, 2), (3, 3)])
    conn.executemany(
        "INSERT INTO tags(id, name, category) VALUES (?, ?, ?)",
        [(10, "温馨", "情绪"), (11, "氛围空镜", "用途"), (12, "背景音乐", "用途"),
         (13, "固定", "运镜"), (14, "手工词", "其他")],
    )
    conn.executemany(
        "INSERT INTO unit_tags(unit_id, tag_id, source) VALUES (?, ?, ?)",
        [(1, 10, "vlm"), (2, 10, "vlm"), (3, 10, "clap"),   # 温馨跨 video/image/audio
         (1, 11, "vlm"), (3, 12, "clap"), (1, 13, "cv"), (1, 14, None)],
    )
    conn.commit()
    conn.close()


def _tags(db: Database) -> dict[tuple[str, str], int]:
    return {
        (str(r["dimension_key"]), str(r["name"])): int(r["id"])
        for r in db.conn.execute("SELECT id, name, dimension_key FROM tags")
    }


def test_fresh_db_has_dimension_keys_and_composite_unique(tmp_path):
    db = Database(str(tmp_path / "fresh.db"))
    dims = _tags(db)
    assert ("video.emotion", "温馨") in dims
    assert ("audio.emotion", "温馨") in dims
    assert ("image.content", "人物") in dims
    assert ("audio.role", "背景音乐") in dims
    assert ("video.visual_use", "氛围空镜") in dims
    # 图片不产出的维度不应该存在
    assert not any(dim == "image.camera_move" for dim, _ in dims)

    # 同名不同维度可以共存
    db.conn.execute(
        "INSERT INTO tags(name, category, dimension_key) VALUES ('测试同名词', '内容', 'video.content')"
    )
    db.conn.execute(
        "INSERT INTO tags(name, category, dimension_key) VALUES ('测试同名词', '内容', 'image.content')"
    )
    # 同一维度内重名被唯一约束挡住
    with pytest.raises(sqlite3.IntegrityError):
        db.conn.execute(
            "INSERT INTO tags(name, category, dimension_key) "
            "VALUES ('测试同名词', '内容', 'video.content')"
        )
    db.close()


def test_legacy_migration_splits_cross_media_tags(tmp_path):
    path = str(tmp_path / "legacy.db")
    _legacy_db(path)
    db = Database(path)

    dims = _tags(db)
    # 温馨 一分为三, 原 id 留给用量最大的维度(并列时 video 优先)
    assert dims[("video.emotion", "温馨")] == 10
    assert ("image.emotion", "温馨") in dims
    assert ("audio.emotion", "温馨") in dims
    assert dims[("video.visual_use", "氛围空镜")] == 11
    assert dims[("audio.role", "背景音乐")] == 12
    assert dims[("video.camera_move", "固定")] == 13
    # 类别不在词表里的标签不静默归类, 落到 .other
    assert ("video.other", "手工词") in dims

    # 标注一条不少, 且各自指向自己维度的标签行
    rows = db.conn.execute(
        "SELECT ut.unit_id, t.name, t.dimension_key, ut.source FROM unit_tags ut "
        "JOIN tags t ON t.id = ut.tag_id ORDER BY ut.unit_id, t.name"
    ).fetchall()
    assert len(rows) == 7
    pairs = {(int(r["unit_id"]), str(r["dimension_key"]), str(r["name"])) for r in rows}
    assert (1, "video.emotion", "温馨") in pairs
    assert (2, "image.emotion", "温馨") in pairs
    assert (3, "audio.emotion", "温馨") in pairs
    assert (1, "video.camera_move", "固定") in pairs

    # 维度与素材类型不允许错配
    bad = db.conn.execute(
        "SELECT COUNT(*) FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id "
        "JOIN units u ON u.id = ut.unit_id JOIN assets a ON a.id = u.asset_id "
        "WHERE t.dimension_key NOT LIKE a.kind || '.%'"
    ).fetchone()[0]
    assert bad == 0
    db.close()


def test_migration_is_idempotent(tmp_path):
    path = str(tmp_path / "twice.db")
    _legacy_db(path)
    Database(path).close()
    first = len(glob.glob(path + ".tagdim-*.bak"))
    assert first == 1

    db = Database(path)
    assert len(glob.glob(path + ".tagdim-*.bak")) == first  # 不会再备份/迁移
    assert db.conn.execute(
        "SELECT COUNT(*) FROM tags WHERE dimension_key IS NULL OR dimension_key = ''"
    ).fetchone()[0] == 0
    db.close()


def test_unit_tag_evidence_check_constraint(tmp_path):
    from semantic_video.models import AssetInfo, MediaUnit, UnitFeatures, UnitResult, UnitTags

    db = Database(str(tmp_path / "ev.db"))
    aid = db.upsert_asset(AssetInfo(path="/v.mp4", name="v.mp4", kind="video"))
    unit_id = db.replace_units(
        aid,
        [UnitResult(
            unit=MediaUnit(index=0, start_time=0.0, end_time=1.0),
            tags=UnitTags(),
            features=UnitFeatures(),
        )],
    )[0]
    tag_id = db.conn.execute(
        "SELECT id FROM tags WHERE dimension_key = 'video.emotion' AND name = '紧张'"
    ).fetchone()["id"]

    # 正常值可写
    db.conn.execute(
        "INSERT INTO unit_tags(unit_id, tag_id, support_count, frame_count) VALUES (?, ?, 2, 3)",
        (unit_id, tag_id),
    )
    db.conn.rollback()

    # support_count > frame_count 必须被 CHECK 挡住
    with pytest.raises(sqlite3.IntegrityError):
        db.conn.execute(
            "INSERT INTO unit_tags(unit_id, tag_id, support_count, frame_count) VALUES (?, ?, 3, 2)",
            (unit_id, tag_id),
        )
    db.conn.rollback()
    db.close()


def test_add_unit_tags_uses_asset_kind_dimension(tmp_path):
    from semantic_video.models import AssetInfo, MediaUnit, UnitFeatures, UnitTags
    from semantic_video.models import UnitResult

    db = Database(str(tmp_path / "kind.db"))
    aid = db.upsert_asset(AssetInfo(path="/p.jpg", name="p.jpg", kind="image"))
    unit_id = db.replace_units(
        aid,
        [UnitResult(
            unit=MediaUnit(index=0, start_time=0.0, end_time=1.0),
            tags=UnitTags(),
            features=UnitFeatures(),
        )],
    )[0]
    db.add_unit_tags(unit_id, [TagHit(name="温馨", source="vlm", category="情绪")])
    row = db.conn.execute(
        "SELECT t.dimension_key FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id "
        "WHERE ut.unit_id = ? AND t.name = '温馨'",
        (unit_id,),
    ).fetchone()
    assert str(row["dimension_key"]) == "image.emotion"
    db.close()
