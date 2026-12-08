"""规则字段映射(ADR 0009): 词表映射、审计交集、幂等写入、不污染 VLM 维度。"""
from semantic_video import ruletags
from semantic_video.db import Database
from semantic_video.models import (
    AssetInfo, MediaUnit, TagHit, UnitFeatures, UnitResult, UnitTags,
)


def test_edit_use_label_maps_free_form_phrases():
    cases = {
        "空镜/一般素材": "空镜素材",
        "氛围空镜(配乐)": "配乐空镜",   # 先匹配更具体的「氛围空镜」
        "带字幕/说明的镜头": "带字幕镜头",
        "静音片段(可配音/字幕)": "静音片段",
        "标题/字幕卡": "标题卡",
        "快切转场": "快切转场",
        "一般素材": "一般素材",
        "某种新建议": "其他建议",
        "": "",
    }
    for raw, want in cases.items():
        assert ruletags.edit_use_label(raw) == want


def test_edit_use_labels_stay_in_vocab():
    from semantic_video.config import EDIT_USE_LABELS, SOUNDSCAPE_LABELS

    for raw in ("空镜/一般素材", "氛围空镜(配乐)", "带字幕/说明的镜头", "静音片段(可配音/字幕)",
                "标题/字幕卡", "快切转场", "一般素材", "未来才会有的值"):
        assert ruletags.edit_use_label(raw) in EDIT_USE_LABELS
    for audio in ("music", "speech", "sfx", "ambience", "silence", "no_audio", "mixed"):
        assert ruletags.soundscape_label(audio) in SOUNDSCAPE_LABELS
    # unknown / 空 不产标签(宁可缺, 不要假的)
    assert ruletags.soundscape_label("unknown") == ""
    assert ruletags.soundscape_label(None) == ""


def test_edit_use_does_not_reuse_visual_use_names():
    """规则词表与 VLM 词表分开: 同名会让 /tags 与筛选面板混维度。"""
    from semantic_video.config import EDIT_USE_LABELS, USE_LABELS

    assert not (set(EDIT_USE_LABELS) & set(USE_LABELS))


def _video_db(tmp_path, rows):
    """建一个库并写入若干视频单元(rows: [(suggested_use, audio)])。"""
    db = Database(str(tmp_path / "t.db"))
    info = AssetInfo(
        path="/v/a.mp4", name="a.mp4", width=640, height=360, fps=25.0, duration=20.0,
    )
    asset_id = db.upsert_asset(info)
    results = [
        UnitResult(
            unit=MediaUnit(index=i, start_time=float(i), end_time=float(i + 1)),
            tags=UnitTags(audio=audio, suggested_use=use),
            features=UnitFeatures(),
        )
        for i, (use, audio) in enumerate(rows)
    ]
    db.replace_units(asset_id, results)
    db.commit()
    return db, asset_id


def _tag_rows(db, source="rule"):
    return {
        (str(r["dimension_key"]), str(r["name"])): int(r["n"])
        for r in db.conn.execute(
            "SELECT t.dimension_key AS dimension_key, t.name AS name, COUNT(*) AS n "
            "  FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id "
            " WHERE ut.source = ? GROUP BY 1, 2",
            (source,),
        )
    }


def test_apply_writes_independent_dimensions_and_is_idempotent(tmp_path):
    db, asset_id = _video_db(tmp_path, [
        ("空镜/一般素材", "music"),
        ("静音片段(可配音/字幕)", "silence"),
        ("氛围空镜(配乐)", "mixed"),
    ])
    plan = ruletags.apply(db)
    assert plan["written"] == 0                 # 默认只出计划
    assert _tag_rows(db) == {}

    ruletags.apply(db, commit=True)
    first = _tag_rows(db)
    assert first[("video.edit_use", "空镜素材")] == 1
    assert first[("video.edit_use", "配乐空镜")] == 1
    assert first[("video.soundscape", "有配乐")] == 1
    assert first[("video.soundscape", "混合声")] == 1
    # 不写进 VLM 的用途维度
    assert ("video.visual_use", "空镜素材") not in first
    assert ("video.visual_use", "配乐空镜") not in first

    ruletags.apply(db, commit=True)             # 再跑一次: 整体替换, 不重复累加
    assert _tag_rows(db) == first
    db.close()


def test_apply_skips_unknown_audio(tmp_path):
    db, _aid = _video_db(tmp_path, [("一般素材", "unknown")])
    ruletags.apply(db, commit=True)
    tags = _tag_rows(db)
    assert tags == {("video.edit_use", "一般素材"): 1}
    db.close()


def test_audit_reports_distribution_and_empty_mirror(tmp_path):
    db, asset_id = _video_db(tmp_path, [
        ("空镜/一般素材", "music"),
        ("空镜/一般素材", "music"),
        ("带字幕/说明的镜头", "speech"),
    ])
    units = [int(r["id"]) for r in db.conn.execute(
        "SELECT id FROM units WHERE asset_id = ? ORDER BY idx", (asset_id,)
    )]
    db.add_unit_tags(units[0], [TagHit(name="空镜", source="vlm", category="景别")])
    db.commit()

    report = ruletags.audit(db.conn)
    assert report["units"] == 3
    assert report["edit_use"]["空镜素材"] == 2
    assert report["soundscape"]["有配乐"] == 2
    mirror = report["empty_mirror"]
    assert mirror["suggested_empty"] == 2      # suggested_use 含「空镜」
    assert mirror["shot_empty"] == 1           # 景别=空镜 只有 1 条
    assert mirror["both"] == 1                 # 交集
    assert mirror["overlap"] == 1.0            # 分母取较小值 1
    assert report["audio_mismatch"]["no_audio_but_asset_has_track"] == 0
    assert report["unmapped"] == []

    text = ruletags.format_audit(report)
    assert "空镜交集" in text and "保持独立" in text
    db.close()


def test_merge_overlaps_is_noop_by_default():
    hits = ruletags.rule_hits("空镜/一般素材", "music")
    assert ruletags.merge_overlaps(hits) == hits    # SUGGESTED_USE_MERGE 为空 -> 不合并
