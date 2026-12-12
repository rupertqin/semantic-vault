import os
import sqlite3

from semantic_vault.config import Config
from semantic_vault.db import SCHEMA, Database, db_path
from semantic_vault.models import (
    AssetInfo, MediaUnit, UnitFeatures, UnitResult, UnitTags, tag_hits,
)


def _result(i, s, e, tags=None):
    return UnitResult(
        unit=MediaUnit(index=i, start_time=s, end_time=e),
        tags=UnitTags(shot_type="static", content="b_roll", audio="music", pace="normal"),
        features=UnitFeatures(brightness=100.0, motion=0.5, face_ratio=0.0, text_score=0.0),
        hits=tag_hits(tags or []),
    )


def test_roundtrip(tmp_path):
    db = Database(str(tmp_path / "test.db"))
    info = AssetInfo(
        path="/v/a.mp4", name="a.mp4", width=1920, height=1080,
        fps=30.0, duration=6.0, total_frames=180,
    )
    vid = db.upsert_asset(info)
    db.replace_units(
        vid,
        [_result(0, 0, 2, ["人物", "有字幕"]), _result(1, 2, 6, ["风景", "静止", "无字幕"])],
    )

    vids = db.list_assets()
    assert len(vids) == 1
    assert vids[0]["unit_count"] == 2

    scenes = db.list_units(vid)
    assert len(scenes) == 2
    assert scenes[0]["tags"] == ["人物", "有字幕"]
    assert scenes[1]["tags"] == ["无字幕", "静止", "风景"]

    assert len(db.list_units(vid, tag="人物")) == 1
    assert len(db.list_units(vid, tag="风景")) == 1

    assert db.resolve_asset("1") == vid
    assert db.resolve_asset("/v/a.mp4") == vid
    assert db.resolve_asset("a.mp4") == vid
    assert db.resolve_asset("missing") is None
    db.close()


def test_upsert_idempotent(tmp_path):
    db = Database(str(tmp_path / "t2.db"))
    info = AssetInfo(path="/v/a.mp4", name="a.mp4")
    v1 = db.upsert_asset(info)
    v2 = db.upsert_asset(info)
    assert v1 == v2
    assert len(db.list_assets()) == 1
    db.close()


def test_replace_scenes_overwrites(tmp_path):
    db = Database(str(tmp_path / "t3.db"))
    info = AssetInfo(path="/v/a.mp4", name="a.mp4")
    vid = db.upsert_asset(info)
    db.replace_units(vid, [_result(0, 0, 2, ["人物"])])
    db.replace_units(vid, [_result(0, 0, 3, ["风景"])])
    scenes = db.list_units(vid)
    assert len(scenes) == 1
    assert scenes[0]["tags"] == ["风景"]
    assert scenes[0]["end_time"] == 3.0
    db.close()


def test_db_path_default(tmp_path):
    cfg = Config()
    cfg.output.dir = str(tmp_path)
    assert db_path(cfg) == os.path.join(str(tmp_path), "semantic_vault.db")


def test_unknown_tag_auto_registered(tmp_path):
    db = Database(str(tmp_path / "t4.db"))
    info = AssetInfo(path="/v/a.mp4", name="a.mp4")
    vid = db.upsert_asset(info)
    db.replace_units(vid, [_result(0, 0, 2, ["自定义标签"])])
    scenes = db.list_units(vid)
    assert scenes[0]["tags"] == ["自定义标签"]
    db.close()


def test_migrate_drops_autoincrement(tmp_path):
    # 模拟旧库(带 AUTOINCREMENT) + 数据, 打开后应自动迁移去掉 AUTOINCREMENT 且保留数据
    path = str(tmp_path / "old.db")
    old_schema = SCHEMA.replace("INTEGER PRIMARY KEY,", "INTEGER PRIMARY KEY AUTOINCREMENT,")
    conn = sqlite3.connect(path)
    conn.executescript(old_schema)
    conn.execute(
        "INSERT INTO assets(path, name, kind) VALUES ('/v/a.mp4', 'a.mp4', 'video')"
    )
    conn.execute("INSERT INTO tags(name, category) VALUES ('自定义', '其他')")
    conn.commit()
    conn.close()

    db = Database(path)  # 触发迁移
    # 数据保留
    assets = db.list_assets()
    assert assets[0]["name"] == "a.mp4"
    assert assets[0]["kind"] == "video"
    assert any(r["name"] == "自定义" for r in db.list_tags())
    # AUTOINCREMENT 已去掉
    for t in ("assets", "units", "tags"):
        sql = db._conn.execute("SELECT sql FROM sqlite_master WHERE name=?", (t,)).fetchone()["sql"]
        assert "AUTOINCREMENT" not in sql
    # upsert 同一资产不再涨 id(老 bug 会每次 +1)
    v1 = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4"))
    v2 = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4"))
    assert v1 == v2 == 1
    db.close()


def test_renumber_ids(tmp_path):
    # 历史空洞 id -> 重排成连续 1..N, 且按"名字"的引用关系保持不变
    db = Database(str(tmp_path / "t7.db"))
    db._conn.execute(
        "INSERT INTO assets(id, path, name, kind) VALUES (4, '/v/b.mp4', 'b.mp4', 'video')"
    )
    db._conn.execute(
        "INSERT INTO assets(id, path, name, kind) VALUES (9, '/v/a.mp4', 'a.mp4', 'video')"
    )
    db._conn.execute(
        "INSERT INTO units(id, asset_id, idx, start_time, end_time, duration) "
        "VALUES (5, 4, 0, 0, 5, 5)"
    )
    db._conn.execute(
        "INSERT INTO units(id, asset_id, idx, start_time, end_time, duration) "
        "VALUES (12, 9, 0, 0, 3, 3)"
    )
    # 远离种子标签表的 id(种子词库已有 100+ 条, 固定 id 容易撞主键)
    db._conn.execute("INSERT INTO tags(id, name, category) VALUES (50000, '自定义X', '其他')")
    db._conn.execute("INSERT INTO unit_tags(unit_id, tag_id) VALUES (5, 50000)")
    pid = db._conn.execute("SELECT id FROM tags WHERE name='人物'").fetchone()["id"]
    db._conn.execute("INSERT INTO unit_tags(unit_id, tag_id) VALUES (12, ?)", (pid,))
    db._conn.commit()

    db.renumber_ids()

    # 三张表 id 都连续 1..N
    for t in ("assets", "units", "tags"):
        ids = [r["id"] for r in db._conn.execute(f"SELECT id FROM {t} ORDER BY id")]
        assert ids == list(range(1, len(ids) + 1)), (t, ids)
    # 引用按名字保持正确(单元->标签、单元->资产)
    def unit_tags_of(asset_id):
        return [
            r["name"]
            for r in db._conn.execute(
                "SELECT t.name FROM unit_tags st JOIN tags t ON t.id=st.tag_id "
                "JOIN units s ON s.id=st.unit_id WHERE s.asset_id=? ORDER BY t.name",
                (asset_id,),
            )
        ]

    assert unit_tags_of(1) == ["自定义X"]   # 原资产 4(b.mp4) 重排为 1
    assert unit_tags_of(2) == ["人物"]      # 原资产 9(a.mp4) 重排为 2
    db.close()


def test_seed_tags_does_not_waste_ids(tmp_path):
    # 预置标签反复 seed 不应让 AUTOINCREMENT 序列跳号(否则 tags.id 会出空洞)
    path = str(tmp_path / "t6.db")
    db = Database(path)
    ids1 = {r["id"] for r in db._conn.execute("SELECT id FROM tags")}
    db.close()

    db = Database(path)
    ids2 = {r["id"] for r in db._conn.execute("SELECT id FROM tags")}
    db.close()

    assert ids1 == ids2
    assert max(ids2) == len(ids2)  # id 连续: 1..N, 无空洞


def test_delete_video_cascades(tmp_path):
    db = Database(str(tmp_path / "t5.db"))
    info = AssetInfo(path="/v/a.mp4", name="a.mp4")
    vid = db.upsert_asset(info)
    db.replace_units(vid, [_result(0, 0, 2, ["人物"]), _result(1, 2, 4, ["风景"])])

    deleted = db.delete_asset(vid)
    assert deleted is not None
    assert deleted["name"] == "a.mp4"
    assert db.list_assets() == []
    assert db.list_units(vid) == []
    # 场景-标签关联也一并删除
    rows = db._conn.execute("SELECT COUNT(*) AS n FROM unit_tags").fetchone()
    assert rows["n"] == 0
    assert db.delete_asset(vid) is None
    db.close()


# ---- 非破坏性重跑 ----

def _user_tag(db, unit_id, name, status="confirmed"):
    row = db._conn.execute("SELECT id FROM tags WHERE name = ?", (name,)).fetchone()
    if row is None:
        cur = db._conn.execute(
            "INSERT INTO tags(name, category) VALUES (?, '其他')", (name,)
        )
        tag_id = cur.lastrowid
    else:
        tag_id = row["id"]
    db._conn.execute(
        "INSERT INTO unit_tags(unit_id, tag_id, source, status) VALUES (?, ?, 'user', ?)",
        (unit_id, tag_id, status),
    )
    db._conn.commit()


def test_replace_scenes_keeps_scene_ids(tmp_path):
    db = Database(str(tmp_path / "n1.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_units(vid, [_result(0, 0, 2, ["人物"]), _result(1, 2, 6, ["风景"])])
    ids = [s["id"] for s in db.list_units(vid)]

    db.replace_units(vid, [_result(0, 0, 2, ["人物"]), _result(1, 2, 6, ["风景"])])
    assert [s["id"] for s in db.list_units(vid)] == ids
    db.close()


def test_rerun_preserves_user_tag(tmp_path):
    db = Database(str(tmp_path / "n2.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_units(vid, [_result(0, 0, 2, ["人物"])])
    unit_id = db.list_units(vid)[0]["id"]
    _user_tag(db, unit_id, "客户指定")

    # 机器标签变化 + 重跑, 人工标签必须保留
    db.replace_units(vid, [_result(0, 0, 2, ["风景"])])
    scene = db.list_units(vid)[0]
    assert scene["id"] == unit_id
    assert "客户指定" in scene["tags"]
    assert scene["user_tags"] == ["客户指定"]
    src = db._conn.execute(
        "SELECT source FROM unit_tags st JOIN tags t ON t.id = st.tag_id "
        "WHERE st.unit_id = ? AND t.name = '客户指定'",
        (unit_id,),
    ).fetchone()["source"]
    assert src == "user"
    db.close()


def test_rerun_rebuilds_machine_tags(tmp_path):
    db = Database(str(tmp_path / "n3.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_units(vid, [_result(0, 0, 2, ["人物", "有字幕"])])
    db.replace_units(vid, [_result(0, 0, 2, ["风景"])])
    assert db.list_units(vid)[0]["tags"] == ["风景"]
    db.close()


def test_rerun_preserves_user_description(tmp_path):
    db = Database(str(tmp_path / "n4.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_units(vid, [_result(0, 0, 2, ["人物"])])
    unit_id = db.list_units(vid)[0]["id"]
    db._conn.execute(
        "UPDATE units SET description = '人工写的描述', description_source = 'user' "
        "WHERE id = ?",
        (unit_id,),
    )
    db._conn.commit()

    r = _result(0, 0, 2, ["人物"])
    r.description = "机器生成的描述"
    r.description_source = "vlm"
    db.replace_units(vid, [r])

    scene = db.list_units(vid)[0]
    assert scene["description"] == "人工写的描述"
    assert scene["description_source"] == "user"
    db.close()


def test_user_tag_kept_when_segment_survives(tmp_path):
    # 旧 0-5 被切成 0-2 / 2-5: 旧切片与 idx 0 重叠, 就地保留 -> 人工标签留在原地
    db = Database(str(tmp_path / "n5.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_units(vid, [_result(0, 0, 5, ["人物"])])
    old_id = db.list_units(vid)[0]["id"]
    _user_tag(db, old_id, "客户指定")

    db.replace_units(vid, [_result(0, 0, 2, ["人物"]), _result(1, 2, 5, ["人物"])])
    scenes = db.list_units(vid)
    assert len(scenes) == 2
    assert scenes[0]["id"] == old_id
    assert scenes[0]["user_tags"] == ["客户指定"]
    assert scenes[1]["user_tags"] == []
    db.close()


def test_user_tag_migrates_when_old_scene_disappears(tmp_path):
    # 旧 0-2 / 2-5 被合并成 0-5: 0-2 这条被删, 人工标签迁到保留的 2-5 上
    db = Database(str(tmp_path / "n5b.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_units(vid, [_result(0, 0, 2, ["人物"]), _result(1, 2, 5, ["人物"])])
    first_id = db.list_units(vid)[0]["id"]
    _user_tag(db, first_id, "客户指定")

    db.replace_units(vid, [_result(0, 0, 5, ["人物"])])
    scenes = db.list_units(vid)
    assert len(scenes) == 1
    assert scenes[0]["user_tags"] == ["客户指定"]
    db.close()


def test_fts_synced_on_write_and_rerun(tmp_path):
    db = Database(str(tmp_path / "n6.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4"))
    r = _result(0, 0, 2, ["人物"])
    r.description = "夜晚森林里独自散步"
    r.description_source = "vlm"
    db.replace_units(vid, [r])
    assert [s["idx"] for s in db.search_units("森林")] == [0]

    r2 = _result(0, 0, 2, ["人物"])
    r2.description = "热闹的城市街头"
    r2.description_source = "vlm"
    db.replace_units(vid, [r2])
    assert db.search_units("森林") == []
    assert [s["idx"] for s in db.search_units("城市")] == [0]
    db.close()


def test_scenes_without_description_and_update(tmp_path):
    db = Database(str(tmp_path / "inc.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_units(vid, [_result(0, 0, 2), _result(1, 2, 6)])

    pending = db.units_without_description()
    assert [r["idx"] for r in pending] == [0, 1]
    assert pending[0]["asset_path"] == "/v/a.mp4"

    db.update_unit_description(pending[0]["id"], "场景：森林\n人物：一个男子", model="m")
    left = db.units_without_description(asset_id=vid)
    assert [r["idx"] for r in left] == [1]
    # 描述写入后立刻可检索(description_tokens + FTS 同步)
    assert db.search_units("森林")
    # 人工描述不被覆盖
    db.conn.execute(
        "UPDATE units SET description_source = 'user' WHERE id = ?", (pending[1]["id"],)
    )
    db.update_unit_description(pending[1]["id"], "机器描述")
    row = db.conn.execute(
        "SELECT description FROM units WHERE id = ?", (pending[1]["id"],)
    ).fetchone()
    assert row["description"] != "机器描述"
    db.close()


def test_image_unit_rerun_keeps_id_and_user_tag(tmp_path):
    db = Database(str(tmp_path / "img.db"))
    asset = db.upsert_asset(AssetInfo(path="/i/p.jpg", name="p.jpg", kind="image"))
    image = UnitResult(unit=MediaUnit(index=0), tags=UnitTags(), features=UnitFeatures())
    db.replace_units(asset, [image])
    unit_id = db.list_units(asset)[0]["id"]
    _user_tag(db, unit_id, "封面")

    again = UnitResult(unit=MediaUnit(index=0), tags=UnitTags(), features=UnitFeatures())
    db.replace_units(asset, [again])
    units = db.list_units(asset)
    assert len(units) == 1
    assert units[0]["id"] == unit_id
    assert units[0]["start_time"] is None and units[0]["end_time"] is None
    assert units[0]["user_tags"] == ["封面"]
    db.close()


def test_tag_provenance_saved(tmp_path):
    db = Database(str(tmp_path / "prov.db"))
    asset = db.upsert_asset(AssetInfo(path="/i/p.jpg", name="p.jpg", kind="image"))
    result = UnitResult(
        unit=MediaUnit(index=0), tags=UnitTags(), features=UnitFeatures(),
        hits=tag_hits(["紧张"], "clap", score=0.42, model_name="clap", model_version="1.2"),
    )
    db.replace_units(asset, [result])
    row = db.conn.execute(
        "SELECT ut.source, ut.score, ut.model_name, ut.model_version "
        "FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id WHERE t.name = '紧张'"
    ).fetchone()
    assert row["source"] == "clap"
    assert row["score"] == 0.42
    assert row["model_name"] == "clap"
    assert row["model_version"] == "1.2"
    db.close()


def test_delete_video_removes_events_and_files(tmp_path):
    from semantic_vault import events
    from semantic_vault.ads import AdCandidate

    db = Database(str(tmp_path / "del.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_units(vid, [_result(0, 0, 2), _result(1, 2, 4)])
    events.save_candidates(db, vid, [AdCandidate(start=0.0, end=4.0, confidence=0.9)])

    scenes = db.list_units(vid)
    thumbs, clips = tmp_path / "thumbs", tmp_path / "clips"
    thumbs.mkdir(); clips.mkdir()
    for row in scenes:
        (thumbs / f"{row['id']}.jpg").write_bytes(b"x")
        (clips / f"{row['id']}.mp4").write_bytes(b"x")
        db.conn.execute(
            "UPDATE units SET thumbnail_path = ?, clip_path = ? WHERE id = ?",
            (str(thumbs / f"{row['id']}.jpg"), str(clips / f"{row['id']}.mp4"), row["id"]),
        )
    db.commit()

    video = db.delete_asset(vid)
    assert video["deleted_files"] == 4                      # 2 缩略图 + 2 切片
    assert not thumbs.exists() and not clips.exists()   # 空目录被回收
    for table in ("events", "event_units", "event_evidence", "units", "unit_tags"):
        n = db.conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"]
        assert n == 0, table
    db.close()


def test_reanalyze_without_caption_keeps_existing_vlm_tags(tmp_path):
    """用 --no-caption 重跑时只重建本次产出的来源, 上次的 vlm 标签不能被抹掉。"""
    from semantic_vault.models import TagHit

    db = Database(str(tmp_path / "rerun.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4", duration=2))
    db.replace_units(vid, [_result(0, 0, 2, ["人物"])])
    uid = db.list_units(vid)[0]["id"]
    db.add_unit_tags(uid, [TagHit(name="紧张", source="vlm")])
    db.commit()
    assert "紧张" in db.list_units(vid)[0]["tags"]

    # 第二次跑: 只有 CV 标签(--no-caption 的等价情况)
    db.replace_units(vid, [_result(0, 0, 2, ["风景"])])
    tags = db.list_units(vid)[0]["tags"]
    assert "紧张" in tags          # vlm 标签保留
    assert "风景" in tags          # cv 标签已更新
    assert [u["id"] for u in db.list_units(vid)] == [uid]   # 主键不变
    db.close()


def test_reanalyze_keeps_clip_path(tmp_path):
    """没跑 extract 的重跑不能把已有 clip_path 抹成 NULL。"""
    db = Database(str(tmp_path / "clip.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4", duration=2))
    db.replace_units(vid, [_result(0, 0, 2, ["人物"])])
    uid = db.list_units(vid)[0]["id"]
    db.set_clip_path(uid, "/out/scene_000.mp4")

    db.replace_units(vid, [_result(0, 0, 2, ["人物"])])     # r.clip_path 为空
    assert db.list_units(vid)[0]["clip_path"] == "/out/scene_000.mp4"

    # 真有新切片时仍然更新
    r = _result(0, 0, 2, ["人物"])
    r.clip_path = "/out/new.mp4"
    db.replace_units(vid, [r])
    assert db.list_units(vid)[0]["clip_path"] == "/out/new.mp4"
    db.close()


def test_units_for_caption_incremental_and_redo(tmp_path):
    """caption 的两个口径: 增量只补缺描述, redo 只重跑机器描述(人工描述永远排除)。"""
    db = Database(str(tmp_path / "cap.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4", duration=6))
    db.replace_units(vid, [_result(0, 0, 2), _result(1, 2, 4), _result(2, 4, 6)])
    ids = [r["id"] for r in db.list_units(vid)]
    db.update_unit_description(ids[0], "机器写的描述", source="vlm", model="m")
    db.update_unit_description(ids[1], "人写的描述", source="user", model="m")

    # 增量: 只有 idx2 没有描述
    assert [r["idx"] for r in db.units_for_caption()] == [2]
    # redo: 只有 idx0 是机器描述; idx1 人工不动, idx2 本来就没描述
    assert [r["idx"] for r in db.units_for_caption(redo=True)] == [0]
    # 候选池: 用 ids 限定, 且 user 描述仍然排除
    rows = db.units_for_caption(redo=True, ids=ids)
    assert [r["idx"] for r in rows] == [0]
    # 音频资产不参与
    aud = db.upsert_asset(AssetInfo(path="/v/a.m4a", name="a.m4a", kind="audio"))
    db.replace_units(aud, [_result(0, 0, 2)])
    assert all(r["asset_kind"] != "audio" for r in db.units_for_caption(redo=False))
    db.close()


def test_replace_tags_by_source_drops_stale_vlm_tags(tmp_path):
    """换词表重跑必须整体替换 vlm 标签, 否则新旧情绪标签并存。"""
    db = Database(str(tmp_path / "vlm.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4", duration=2))
    db.replace_units(vid, [_result(0, 0, 2, ["人物"])])
    uid = db.list_units(vid)[0]["id"]
    db.add_unit_tags(uid, ["孤独", "紧张"], source="vlm")
    db.add_unit_tags(uid, ["我的标注"], source="user")

    db.replace_tags_by_source(uid, "vlm", tag_hits(["中性"], source="vlm"))
    names = {t["name"] for t in db.unit_tags_detail([uid])[uid]}
    assert "孤独" not in names and "紧张" not in names
    assert "中性" in names
    assert "我的标注" in names          # 人工标签不受影响
    db.close()


def test_replace_units_batch_prune_false_keeps_unprocessed(tmp_path):
    """批量检查点写入: 只写这批, 不能把还没跑到的单元当「已删除」清掉。"""
    db = Database(str(tmp_path / "batch.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4", duration=6))
    results = [_result(0, 0, 2), _result(1, 2, 4), _result(2, 4, 6)]
    db.replace_units(vid, results)

    db.replace_units(vid, results[:1], prune=False)      # 只写第一个
    rows = db.list_units(vid)
    assert len(rows) == 3                                # 另外两个还在
    assert [r["idx"] for r in rows] == [0, 1, 2]         # idx 没有停在负区

    db.replace_units(vid, results[:2], prune=True)       # 收尾: 少了一个就删掉
    rows = db.list_units(vid)
    assert len(rows) == 2
    assert [r["idx"] for r in rows] == [0, 1]
    db.close()
