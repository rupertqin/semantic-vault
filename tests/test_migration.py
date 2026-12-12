"""旧库(videos/scenes) -> assets/units 迁移测试。"""
import glob
import re
import sqlite3

from semantic_vault import events
from semantic_vault.db import Database

LEGACY_SCHEMA = """
CREATE TABLE videos (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
    width INTEGER DEFAULT 0, height INTEGER DEFAULT 0, fps REAL DEFAULT 0,
    total_frames INTEGER DEFAULT 0, duration REAL, has_audio INTEGER DEFAULT 0,
    created_at TEXT, analyzed_at TEXT
);
CREATE TABLE scenes (
    id INTEGER PRIMARY KEY,
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL, start REAL NOT NULL, end REAL NOT NULL,
    duration REAL NOT NULL,
    frame_start INTEGER DEFAULT 0, frame_end INTEGER DEFAULT 0,
    shot_type TEXT, content TEXT, audio TEXT, pace TEXT, suggested_use TEXT,
    clip_path TEXT, description TEXT, description_tokens TEXT,
    description_source TEXT, description_model TEXT, description_at TEXT,
    brightness REAL, saturation REAL, sharpness REAL, motion REAL,
    face_ratio REAL, text_score REAL, lower_text_score REAL,
    mean_r REAL, mean_g REAL, mean_b REAL,
    rms REAL, zcr REAL, speech_ratio REAL, music_ratio REAL, silence_ratio REAL,
    thumbnail_path TEXT,
    UNIQUE(video_id, idx)
);
CREATE TABLE tags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE, category TEXT
);
CREATE TABLE scene_tags (
    scene_id INTEGER NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
    tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    source TEXT, confidence REAL, status TEXT,
    PRIMARY KEY (scene_id, tag_id)
);
CREATE TABLE events (
    id INTEGER PRIMARY KEY,
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, start REAL NOT NULL, end REAL NOT NULL,
    subtype TEXT, status TEXT, status_source TEXT, confidence REAL, score REAL,
    keywords TEXT, detector TEXT, model TEXT, model_version TEXT, note TEXT,
    created_at TEXT, updated_at TEXT
);
CREATE TABLE event_clips (
    event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    scene_id INTEGER NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
    overlap REAL, PRIMARY KEY (event_id, scene_id)
);
CREATE TABLE event_evidence (
    id INTEGER PRIMARY KEY,
    event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    t REAL, source TEXT, text TEXT, score REAL, frame_path TEXT
);
CREATE VIRTUAL TABLE scenes_fts USING fts5(
    scene_id UNINDEXED, description_tokens, tags_text, tokenize = 'unicode61'
);
"""


# 第 2 代旧库: 表名带 media_ 前缀(多模态第一版), 列名已是 asset_id/start_time/end_time
MEDIA_SCHEMA = """
CREATE TABLE media_assets (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'video', mime TEXT, size_bytes INTEGER DEFAULT 0,
    width INTEGER DEFAULT 0, height INTEGER DEFAULT 0, fps REAL DEFAULT 0,
    total_frames INTEGER DEFAULT 0, duration REAL, has_audio INTEGER DEFAULT 0,
    bitrate INTEGER, sample_rate INTEGER, channels INTEGER, meta_json TEXT,
    created_at TEXT, analyzed_at TEXT
);
CREATE TABLE media_units (
    id INTEGER PRIMARY KEY,
    asset_id INTEGER NOT NULL REFERENCES media_assets(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL, start_time REAL, end_time REAL, duration REAL,
    frame_start INTEGER DEFAULT 0, frame_end INTEGER DEFAULT 0,
    shot_type TEXT, content TEXT, audio TEXT, pace TEXT, suggested_use TEXT,
    clip_path TEXT, description TEXT, description_tokens TEXT,
    description_source TEXT, description_model TEXT, description_at TEXT,
    ocr_text TEXT, ocr_tokens TEXT, features_json TEXT, thumbnail_path TEXT,
    brightness REAL, saturation REAL, sharpness REAL, motion REAL,
    face_ratio REAL, text_score REAL, mean_r REAL, mean_g REAL, mean_b REAL,
    rms REAL, zcr REAL, speech_ratio REAL, music_ratio REAL, silence_ratio REAL,
    UNIQUE(asset_id, idx)
);
CREATE TABLE tags (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, category TEXT
);
CREATE TABLE media_unit_tags (
    unit_id INTEGER NOT NULL REFERENCES media_units(id) ON DELETE CASCADE,
    tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    source TEXT, score REAL, confidence REAL, model_name TEXT,
    model_version TEXT, status TEXT,
    PRIMARY KEY (unit_id, tag_id)
);
CREATE VIRTUAL TABLE media_units_fts USING fts5(
    unit_id UNINDEXED, description_tokens, tags_text, ocr_tokens,
    tokenize = 'unicode61'
);
CREATE TABLE unit_embeddings (
    unit_id INTEGER NOT NULL REFERENCES media_units(id) ON DELETE CASCADE,
    model_name TEXT NOT NULL, model_version TEXT, dim INTEGER NOT NULL,
    vector BLOB NOT NULL, created_at TEXT, PRIMARY KEY (unit_id, model_name)
);
"""


def _media_db(path):
    conn = sqlite3.connect(path)
    conn.executescript(MEDIA_SCHEMA)
    conn.execute(
        "INSERT INTO media_assets(id, path, name, kind, duration, sample_rate, channels) "
        "VALUES (3, '/a/bgm.mp3', 'bgm.mp3', 'audio', 3.0, 44100, 2)"
    )
    conn.execute(
        "INSERT INTO media_units(id, asset_id, idx, start_time, end_time, duration, "
        "description, description_source) VALUES (21, 3, 0, 0, 3, 3, '夜晚森林', 'dsp')"
    )
    conn.execute("INSERT INTO tags(id, name, category) VALUES (3, '客户指定', '其他')")
    conn.execute(
        "INSERT INTO media_unit_tags(unit_id, tag_id, source, status) "
        "VALUES (21, 3, 'user', 'confirmed')"
    )
    conn.execute(
        "INSERT INTO media_units_fts(unit_id, description_tokens, tags_text, ocr_tokens) "
        "VALUES (21, '夜晚 森林', '', '')"
    )
    conn.execute(
        "INSERT INTO unit_embeddings(unit_id, model_name, model_version, dim, vector) "
        "VALUES (21, 'clap', '1', 2, x'0000803f00000000')"
    )
    conn.commit()
    conn.close()


def _legacy_db(path):
    conn = sqlite3.connect(path)
    conn.executescript(LEGACY_SCHEMA)
    conn.execute(
        "INSERT INTO videos(id, path, name, width, height, fps, duration) "
        "VALUES (7, '/v/old.mp4', 'old.mp4', 1920, 1080, 25, 5)"
    )
    conn.execute(
        "INSERT INTO scenes(id, video_id, idx, start, end, duration, description, "
        "description_source) VALUES (11, 7, 0, 0, 2, 2, '夜晚森林里独自散步', 'vlm')"
    )
    conn.execute(
        "INSERT INTO scenes(id, video_id, idx, start, end, duration, description, "
        "description_source) VALUES (12, 7, 1, 2, 5, 3, '清晨的山谷', 'vlm')"
    )
    conn.execute("INSERT INTO tags(id, name, category) VALUES (3, '客户指定', '其他')")
    conn.execute("INSERT INTO scene_tags(scene_id, tag_id, source, status) "
                 "VALUES (11, 3, 'user', 'confirmed')")
    conn.execute(
        "INSERT INTO events(id, video_id, kind, start, end, status, status_source) "
        "VALUES (5, 7, 'advertisement', 0, 5, 'confirmed', 'user')"
    )
    conn.execute("INSERT INTO event_clips(event_id, scene_id, overlap) VALUES (5, 11, 2)")
    conn.execute(
        "INSERT INTO event_evidence(event_id, t, source, text) "
        "VALUES (5, 1.0, 'ocr', '广告')"
    )
    conn.commit()
    conn.close()


def _tables(db):
    return {
        r["name"]
        for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }


def test_legacy_db_migrates_and_preserves_ids(tmp_path):
    path = str(tmp_path / "legacy.db")
    _legacy_db(path)

    db = Database(path)
    assert db.migrated is True
    tables = _tables(db)
    for new in ("assets", "units", "unit_tags", "event_units",
                "units_fts"):
        assert new in tables, new
    for old in ("videos", "scenes", "scene_tags", "event_clips", "scenes_fts"):
        assert old not in tables, old

    # 主键原样保留
    asset = db.get_asset(7)
    assert asset["name"] == "old.mp4"
    assert asset["kind"] == "video"
    units = db.list_units(7)
    assert [u["id"] for u in units] == [11, 12]
    assert units[0]["start_time"] == 0 and units[0]["end_time"] == 2

    # 人工标签跟着原单元
    assert units[0]["user_tags"] == ["客户指定"]
    assert db.search_units("森林")[0]["id"] == 11

    # 事件表改名/改列, 与单元的映射保留
    rows = events.list_events(db, asset_id=7)
    assert len(rows) == 1
    assert rows[0]["asset_id"] == 7
    assert rows[0]["status_source"] == "user"
    assert [u["unit_id"] for u in events.event_units(db, 5)] == [11]

    # 迁移前备份存在
    assert glob.glob(path + ".bak-*")

    # 幂等: 再打开一次不迁移、不丢数据
    db.close()
    db2 = Database(path)
    assert db2.migrated is False
    assert [u["id"] for u in db2.list_units(7)] == [11, 12]
    assert db2.search_units("森林")[0]["id"] == 11

    # 旧库 start/end 是 NOT NULL: 迁移后必须能写入图片单元(时间为 NULL)
    from semantic_vault.models import (
        AssetInfo, MediaUnit, UnitFeatures, UnitResult, UnitTags,
    )

    image = db2.upsert_asset(AssetInfo(path="/i/p.jpg", name="p.jpg", kind="image"))
    db2.replace_units(image, [
        UnitResult(unit=MediaUnit(index=0), tags=UnitTags(), features=UnitFeatures())
    ])
    unit = db2.list_units(image)[0]
    assert unit["start_time"] is None and unit["end_time"] is None
    db2.close()


def test_media_prefixed_db_migrates_to_short_names(tmp_path):
    path = str(tmp_path / "media.db")
    _media_db(path)

    db = Database(path)
    assert db.migrated is True
    tables = _tables(db)
    for new in ("assets", "units", "unit_tags", "units_fts"):
        assert new in tables, new
    for old in ("media_assets", "media_units", "media_unit_tags", "media_units_fts",
                "unit_embeddings"):
        assert old not in tables, old
    assert "embeddings" in tables

    # 向量随表改名保留(CLAP 的 embedding 不能丢)
    assert [uid for uid, _, _ in db.iter_embeddings("clap")] == [21]

    # 主键与人工标注原样保留
    assert db.get_asset(3)["name"] == "bgm.mp3"
    assert db.get_asset(3)["kind"] == "audio"
    units = db.list_units(3)
    assert [u["id"] for u in units] == [21]
    assert units[0]["user_tags"] == ["客户指定"]

    # FTS 迁移后重建, 旧描述仍可检索
    assert db.search_units("森林")[0]["id"] == 21

    # 备份存在
    assert glob.glob(path + ".bak-*")

    # 幂等: 再打开不迁移
    db.close()
    db2 = Database(path)
    assert db2.migrated is False
    assert [u["id"] for u in db2.list_units(3)] == [21]
    db2.close()


def test_already_renamed_db_relaxes_duration(tmp_path):
    """已改名但 duration 仍 NOT NULL 的库(真实升级路径上的中间态)要能自动修补。"""
    from semantic_vault.models import (
        AssetInfo, MediaUnit, UnitFeatures, UnitResult, UnitTags,
    )

    path = str(tmp_path / "renamed.db")
    db = Database(path)
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4", duration=2))
    db.replace_units(vid, [
        UnitResult(unit=MediaUnit(index=0, start_time=0, end_time=2),
                   tags=UnitTags(), features=UnitFeatures())
    ])
    # 把 duration 改回 NOT NULL, 模拟"表名已升级但列约束没放宽"的库
    sql = db.conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='units'"
    ).fetchone()[0]
    tight = re.sub(r"\bduration\b\s+REAL", "duration REAL NOT NULL", sql, count=1)
    assert tight != sql
    db.conn.execute("PRAGMA foreign_keys = OFF")
    cols = [r[1] for r in db.conn.execute("PRAGMA table_info(units)")]
    collist = ", ".join(cols)
    db.conn.execute(tight.replace("CREATE TABLE units", "CREATE TABLE units_new", 1))
    db.conn.execute(f"INSERT INTO units_new ({collist}) SELECT {collist} FROM units")
    db.conn.execute("DROP TABLE units")
    db.conn.execute("ALTER TABLE units_new RENAME TO units")
    db.conn.commit()
    db.close()

    db = Database(path)
    assert db.migrated is True
    # 原数据仍在(重建表不能丢行)
    assert [u["id"] for u in db.list_units(vid)] == [1]

    image = db.upsert_asset(AssetInfo(path="/i/p.jpg", name="p.jpg", kind="image"))
    db.replace_units(image, [
        UnitResult(unit=MediaUnit(index=0), tags=UnitTags(), features=UnitFeatures())
    ])
    unit = db.list_units(image)[0]
    assert unit["start_time"] is None and unit["duration"] is None
    db.close()

    # 幂等: 再次打开不再修补
    db2 = Database(path)
    assert db2.migrated is False
    assert [u["id"] for u in db2.list_units(vid)] == [1]
    db2.close()
