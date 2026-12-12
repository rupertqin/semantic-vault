"""画面事实 + 判定列: 建表/迁移/写入/重判查询/覆盖率。"""
import sqlite3

from semantic_vault.db import _UNIT_SET_COLUMNS, _unit_values, Database
from semantic_vault.models import (
    AssetInfo, MediaUnit, TagHit, UnitFeatures, UnitResult, UnitTags, tag_hits,
)

FACT_COLUMNS = ("text_lines", "subtitle_band", "ocr_frames")
SCREEN_COLUMNS = (
    "is_ad", "ad_hits", "text_card", "text_level", "has_subtitle", "screen_version",
)
ALL_COLUMNS = FACT_COLUMNS + SCREEN_COLUMNS


def _result(i, s, e, **kwargs):
    return UnitResult(
        unit=MediaUnit(index=i, start_time=s, end_time=e),
        tags=UnitTags(shot_type="static", content="b_roll", audio="music", pace="normal"),
        features=UnitFeatures(brightness=100.0, motion=0.5, face_ratio=0.0, text_score=0.0),
        hits=tag_hits([]),
        **kwargs,
    )


def _asset(db):
    info = AssetInfo(path="/v/a.mp4", name="a.mp4", width=1920, height=1080,
                     fps=30.0, duration=6.0, total_frames=180)
    return db.upsert_asset(info)


def _verdict_fields(**kwargs):
    base = dict(
        is_ad=False, ad_hits="", text_card=False, text_level="sparse",
        has_subtitle=False, subtitle_band=0.0, screen_version=1,
    )
    base.update(kwargs)
    return base


def test_new_columns_exist(tmp_path):
    db = Database(str(tmp_path / "facts.db"))
    cols = {r[1] for r in db.conn.execute("PRAGMA table_info(units)")}
    for name in ALL_COLUMNS:
        assert name in cols
    db.close()


def test_unit_set_columns_aligned(tmp_path):
    """_UNIT_SET_COLUMNS 与 _unit_values 必须一一对应, 否则 INSERT 会错位。"""
    r = _result(
        0, 0.0, 2.0, text_lines=9, ocr_frames='{"v": 1, "frames": []}',
        **_verdict_fields(is_ad=True, ad_hits="娱乐城", subtitle_band=0.21),
    )
    values = _unit_values(r, "场景：街头", "vlm", "m", "2026-01-01", "", None, None)
    assert len(values) == len(_UNIT_SET_COLUMNS)


def test_facts_roundtrip_keeps_zero(tmp_path):
    """0 表示「算过且没有文字」, 必须是 0 而不是 NULL —— 生成侧靠它区分「没算过」。"""
    db = Database(str(tmp_path / "zero.db"))
    asset = _asset(db)
    db.replace_units(asset, [_result(
        0, 0.0, 2.0, text_lines=0, ocr_frames='{"v": 1, "frames": []}',
        **_verdict_fields(text_level="none"),
    )])
    row = db.conn.execute(
        "SELECT text_lines, subtitle_band, ocr_frames, is_ad, text_level, screen_version "
        "FROM units WHERE asset_id = ?", (asset,)
    ).fetchone()
    assert row["text_lines"] == 0
    assert row["subtitle_band"] == 0.0
    assert row["ocr_frames"]
    assert row["is_ad"] == 0
    assert row["text_level"] == "none"
    assert row["screen_version"] == 1
    db.close()


def test_no_verdict_writes_null(tmp_path):
    """没判过(ocr_frames 空)时判定列写 NULL, 别把「没算过」写成「算过且不是广告」。"""
    db = Database(str(tmp_path / "nov.db"))
    asset = _asset(db)
    db.replace_units(asset, [_result(0, 0.0, 2.0)])
    row = db.conn.execute(
        "SELECT ocr_frames, is_ad, ad_hits, screen_version FROM units WHERE asset_id = ?",
        (asset,),
    ).fetchone()
    assert row["ocr_frames"] is None
    assert row["is_ad"] is None
    assert row["screen_version"] is None
    db.close()


def test_update_keeps_old_facts_when_not_computed(tmp_path):
    """OCR 不可用时重跑(事实为空)不能把已有事实与判定抹成 NULL。"""
    db = Database(str(tmp_path / "keep.db"))
    asset = _asset(db)
    db.replace_units(asset, [_result(
        0, 0.0, 2.0, text_lines=40, ocr_frames='{"v": 1, "frames": []}',
        **_verdict_fields(is_ad=True, ad_hits="百家乐", text_card=True),
    )])
    db.replace_units(asset, [_result(0, 0.0, 2.0)])      # 这次没算事实
    row = db.conn.execute(
        "SELECT text_lines, ocr_frames, is_ad, ad_hits, text_card, screen_version "
        "FROM units WHERE asset_id = ?", (asset,)
    ).fetchone()
    assert row["text_lines"] == 40
    assert row["ocr_frames"]
    assert row["is_ad"] == 1
    assert row["ad_hits"] == "百家乐"
    assert row["text_card"] == 1
    assert row["screen_version"] == 1
    db.close()


def test_units_missing_screen_and_updates(tmp_path):
    db = Database(str(tmp_path / "backfill.db"))
    asset = _asset(db)
    db.replace_units(asset, [_result(0, 0.0, 2.0), _result(1, 2.0, 6.0)])
    # 两个单元都没算过
    assert len(db.units_missing_screen(version=1)) == 2

    db.update_unit_facts(1, 12, '{"v": 1, "frames": []}')
    db.update_unit_screen(1, **_verdict_fields(subtitle_band=0.18, has_subtitle=True))
    db.commit()
    missing = db.units_missing_screen(version=1)
    assert [r["idx"] for r in missing] == [1]
    assert db.screen_coverage(1) == (1, 2)

    # force 时不看版本
    assert len(db.units_missing_screen(version=1, force=True)) == 2
    # 版本升级: 已有的也过期
    assert [r["idx"] for r in db.units_missing_screen(version=2)] == [0, 1]


def test_migrate_adds_columns_to_old_db(tmp_path):
    """老库(units 无这些列)打开后自动补列且幂等, 旧数据读出为 NULL。"""
    path = str(tmp_path / "old.db")
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE units (id INTEGER PRIMARY KEY, asset_id INTEGER NOT NULL, idx INTEGER NOT NULL,"
        " start_time REAL, end_time REAL, duration REAL, description TEXT, ocr_text TEXT,"
        " UNIQUE(asset_id, idx))"
    )
    conn.execute(
        "CREATE TABLE assets (id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, name TEXT,"
        " kind TEXT NOT NULL DEFAULT 'video')"
    )
    conn.execute("INSERT INTO assets (id, path, name) VALUES (1, '/v/a.mp4', 'a.mp4')")
    conn.execute("INSERT INTO units (id, asset_id, idx, start_time, end_time, description)"
                 " VALUES (1, 1, 0, 0.0, 2.0, '场景：旧库')")
    conn.commit()
    conn.close()

    db = Database(path)
    cols = {r[1] for r in db.conn.execute("PRAGMA table_info(units)")}
    for name in ALL_COLUMNS:
        assert name in cols
    row = db.conn.execute(
        "SELECT text_lines, subtitle_band, ocr_frames, is_ad, screen_version "
        "FROM units WHERE id = 1"
    ).fetchone()
    assert row["text_lines"] is None
    assert row["screen_version"] is None
    db.close()

    again = Database(path)     # 幂等: 再开一次不报错
    assert {r[1] for r in again.conn.execute("PRAGMA table_info(units)")} >= set(ALL_COLUMNS)
    again.close()


def test_wal_enabled(tmp_path):
    db = Database(str(tmp_path / "wal.db"))
    mode = db.conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert str(mode).lower() == "wal"
    db.close()


def test_reopen_readonly_after_wal(tmp_path):
    """WAL 库必须能被只读连接读(生成侧就是这样读的)。"""
    path = str(tmp_path / "ro.db")
    db = Database(path)
    asset = _asset(db)
    db.replace_units(asset, [_result(
        0, 0.0, 2.0, text_lines=3, ocr_frames='{"v": 1, "frames": []}',
        **_verdict_fields(),
    )])
    db.close()

    ro = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        count = ro.execute(
            "SELECT COUNT(*) FROM units WHERE screen_version IS NOT NULL"
        ).fetchone()[0]
        assert count == 1
    finally:
        ro.close()


def _subtitle_names(db, unit_id):
    return {
        r["name"] for r in db.conn.execute(
            "SELECT t.name FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id "
            "WHERE ut.unit_id = ? AND t.category = '字幕'",
            (unit_id,),
        )
    }


def test_reconcile_subtitle_tags_follows_screen_verdict(tmp_path):
    """旧库按像素阈值写错的「有字幕」按 screen 判定纠正。"""
    db = Database(str(tmp_path / "sub.db"))
    asset = _asset(db)
    ids = db.replace_units(asset, [
        _result(
            0, 0.0, 2.0, ocr_frames='{"v": 1, "frames": []}',
            **_verdict_fields(has_subtitle=False),
        ),
    ])
    uid = ids[0]
    db.add_unit_tags(uid, ["有字幕"], source="cv", sync=True)
    assert _subtitle_names(db, uid) == {"有字幕"}

    assert db.reconcile_subtitle_tags() == 1
    assert _subtitle_names(db, uid) == {"无字幕"}
    assert db.reconcile_subtitle_tags() == 0      # 已正确则幂等
    db.close()


def test_reconcile_keeps_user_subtitle_tag(tmp_path):
    """人工标的字幕优先，不被 screen 判定覆盖。"""
    db = Database(str(tmp_path / "subuser.db"))
    asset = _asset(db)
    ids = db.replace_units(asset, [
        _result(
            0, 0.0, 2.0, ocr_frames='{"v": 1, "frames": []}',
            **_verdict_fields(has_subtitle=False),
        ),
    ])
    uid = ids[0]
    db.add_unit_tags(
        uid, [TagHit(name="有字幕", source="user", category="字幕")], sync=True
    )
    assert db.reconcile_subtitle_tags() == 0
    assert _subtitle_names(db, uid) == {"有字幕"}
    db.close()
