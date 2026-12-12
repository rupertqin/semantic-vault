"""广告事件: 落库、clip 映射、派生标签、人工判定优先。"""
from semantic_vault import events
from semantic_vault.ads import AdCandidate, Evidence
from semantic_vault.db import Database
from semantic_vault.models import MediaUnit, UnitFeatures, UnitResult, UnitTags, AssetInfo


def _scene(i, s, e):
    return UnitResult(
        unit=MediaUnit(index=i, start_time=s, end_time=e),
        tags=UnitTags(shot_type="static", content="b_roll", audio="music", pace="normal"),
        features=UnitFeatures(brightness=100.0),
    )


def _setup(tmp_path, name="e.db"):
    db = Database(str(tmp_path / name))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_units(vid, [_scene(0, 0, 10), _scene(1, 10, 20), _scene(2, 20, 30)])
    return db, vid


def _candidate(start=8.0, end=18.0, status="detected", conf=0.8):
    return AdCandidate(
        start=start, end=end, confidence=conf, subtype="gambling",
        score=3.0, keywords=["百家乐", "首存"], status=status,
        evidence=[Evidence(t=start, source="ocr", text="百家乐 首存100%", score=3.0)],
    )


def test_save_candidates_creates_event_and_evidence(tmp_path):
    db, vid = _setup(tmp_path)
    ids = events.save_candidates(db, vid, [_candidate()])
    assert len(ids) == 1

    rows = events.list_events(db, asset_id=vid)
    assert len(rows) == 1
    assert rows[0]["status"] == "detected"
    assert rows[0]["status_source"] == "auto"
    assert "百家乐" in rows[0]["keywords"]

    evidence = events.event_evidence(db, ids[0])
    assert len(evidence) == 1
    assert evidence[0]["source"] == "ocr"
    db.close()


def test_event_maps_overlapping_clips(tmp_path):
    db, vid = _setup(tmp_path)
    ids = events.save_candidates(db, vid, [_candidate(8.0, 18.0)])
    clips = events.event_units(db, ids[0])
    assert [c["idx"] for c in clips] == [0, 1]      # 8-10 与 10-18 都有重叠
    assert [c["unit_id"] for c in clips] == sorted(c["unit_id"] for c in clips)
    db.close()


def test_derived_tags_written_to_clips(tmp_path):
    db, vid = _setup(tmp_path)
    events.save_candidates(db, vid, [_candidate()])
    scenes = db.list_units(vid)
    assert "广告" in scenes[0]["tags"]
    assert "博彩广告" in scenes[0]["tags"]
    assert "广告" not in scenes[2]["tags"]           # 20-30s 不在事件内
    ad_ids = events.ad_unit_ids(db)
    assert ad_ids == {scenes[0]["id"], scenes[1]["id"]}
    db.close()


def test_rejected_event_removes_tags_and_is_not_ad(tmp_path):
    db, vid = _setup(tmp_path)
    ids = events.save_candidates(db, vid, [_candidate()])
    events.set_status(db, ids[0], "rejected", note="误报")

    scenes = db.list_units(vid)
    assert "广告" not in scenes[0]["tags"]
    assert events.ad_unit_ids(db) == set()
    event = events.get_event(db, ids[0])
    assert event["status_source"] == "user"
    db.close()


def test_user_label_survives_rescan(tmp_path):
    db, vid = _setup(tmp_path)
    ids = events.save_candidates(db, vid, [_candidate()])
    events.set_status(db, ids[0], "confirmed")

    # 同区间再扫一次: 人工判定的事件保留, 不再重复建
    new_ids = events.save_candidates(db, vid, [_candidate()])
    assert new_ids == []
    rows = events.list_events(db, asset_id=vid)
    assert len(rows) == 1
    assert rows[0]["id"] == ids[0]
    assert rows[0]["status"] == "confirmed"
    assert events.ad_unit_ids(db)             # 标签仍在
    db.close()


def test_rescan_rebuilds_machine_events(tmp_path):
    db, vid = _setup(tmp_path)
    events.save_candidates(db, vid, [_candidate(0.0, 5.0)])
    second = events.save_candidates(db, vid, [_candidate(20.0, 28.0)])
    rows = events.list_events(db, asset_id=vid)
    assert len(rows) == 1                       # 机器事件整段重建
    assert rows[0]["id"] == second[0]
    assert rows[0]["start"] == 20.0
    # 旧事件覆盖的 clip 标签已撤回, 新事件覆盖的 clip 有标签
    scenes = db.list_units(vid)
    assert "广告" not in scenes[0]["tags"]
    assert "广告" in scenes[2]["tags"]
    db.close()


def test_delete_events_keeps_user_events(tmp_path):
    db, vid = _setup(tmp_path)
    ids = events.save_candidates(db, vid, [_candidate(0.0, 5.0), _candidate(20.0, 28.0)])
    events.set_status(db, ids[0], "confirmed")

    removed = events.delete_events(db, vid)
    assert removed == 1
    rows = events.list_events(db, asset_id=vid)
    assert len(rows) == 1
    assert rows[0]["id"] == ids[0]
    db.close()


def test_set_status_validates(tmp_path):
    db, vid = _setup(tmp_path)
    ids = events.save_candidates(db, vid, [_candidate()])
    try:
        events.set_status(db, ids[0], "bogus")
    except ValueError as exc:
        assert "非法状态" in str(exc)
    else:
        raise AssertionError("应当拒绝非法状态")
    assert events.get_event(db, 9999) is None
    db.close()


def test_analyze_rerun_keeps_ad_tags(tmp_path):
    db, vid = _setup(tmp_path)
    events.save_candidates(db, vid, [_candidate()])
    # 重跑 analyze 场景(机器标签重建) 不应抹掉事件派生的广告标签
    db.replace_units(vid, [_scene(0, 0, 10), _scene(1, 10, 20), _scene(2, 20, 30)])
    assert "广告" in db.list_units(vid)[0]["tags"]
    db.close()
