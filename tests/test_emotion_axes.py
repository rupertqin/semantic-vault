"""情绪双轴(ADR 0009): 词表->数值、units 列往返、缺值不清旧值、多帧证据。"""
from semantic_vault.caption import CaptionResult
from semantic_vault.config import (
    AROUSAL_LABELS, AROUSAL_VALUES, VALENCE_LABELS, VALENCE_VALUES, Config,
)
from semantic_vault.db import Database
from semantic_vault.models import (
    AssetInfo, MediaUnit, UnitFeatures, UnitResult, UnitTags,
)
from semantic_vault.pipeline import _vlm_hits


def test_axis_labels_map_to_ordered_values():
    assert VALENCE_LABELS == ("负面", "中性", "正面")
    assert AROUSAL_LABELS == ("低", "中", "高")
    # 数值只给检索排序用, 顺序必须与档位一致(负->正, 低->高)
    assert [VALENCE_VALUES[x] for x in VALENCE_LABELS] == [-1.0, 0.0, 1.0]
    assert [AROUSAL_VALUES[x] for x in AROUSAL_LABELS] == [0.0, 1.0, 2.0]


def _unit(index=0, **emotion):
    return UnitResult(
        unit=MediaUnit(index=index, start_time=float(index), end_time=float(index + 1)),
        tags=UnitTags(audio="music"),
        features=UnitFeatures(),
        **emotion,
    )


def _emotion_row(db, unit_id):
    row = db.conn.execute(
        "SELECT valence, arousal, emotion_model, emotion_version FROM units WHERE id = ?",
        (unit_id,),
    ).fetchone()
    return (row["valence"], row["arousal"], row["emotion_model"], row["emotion_version"])


def test_units_columns_roundtrip_and_survive_missing_values(tmp_path):
    db = Database(str(tmp_path / "e.db"))
    asset_id = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4"))
    unit_id = db.replace_units(asset_id, [
        _unit(0, valence=-1.0, arousal=2.0, emotion_model="m", emotion_version="1.0"),
    ])[0]
    assert _emotion_row(db, unit_id) == (-1.0, 2.0, "m", "1.0")

    # 重跑但模型这次没判出双轴: 旧值必须保留(与 _facts_values 的 old 兜底一致)
    db.replace_units(asset_id, [_unit(0)])
    assert _emotion_row(db, unit_id) == (-1.0, 2.0, "m", "1.0")
    db.close()


def test_update_unit_emotion_only_touches_given_fields(tmp_path):
    db = Database(str(tmp_path / "e2.db"))
    asset_id = db.upsert_asset(AssetInfo(path="/v/b.mp4", name="b.mp4"))
    unit_id = db.replace_units(asset_id, [
        _unit(0, valence=1.0, arousal=1.0, emotion_model="m1", emotion_version="1"),
    ])[0]

    db.update_unit_emotion(unit_id, -1.0, None, model="m2", version="2")
    assert _emotion_row(db, unit_id) == (-1.0, 1.0, "m2", "2")

    db.update_unit_emotion(unit_id, None, None)      # 什么都没给: 不写、不清
    assert _emotion_row(db, unit_id) == (-1.0, 1.0, "m2", "2")
    db.close()


def test_multiframe_evidence_only_written_for_multi_frame_runs():
    cfg = Config()
    single = CaptionResult(mood=["紧张"], shot_scale="中景", frame_count=1)
    hits = {h.name: h for h in _vlm_hits(single, cfg)}
    assert hits["紧张"].support_count is None          # 单帧不写 1/1
    assert hits["紧张"].frame_count is None
    assert hits["紧张"].status == "detected"

    multi = CaptionResult(
        mood=["紧张"], shot_scale="中景", frame_count=3,
        support={"情绪:紧张": 3, "景别:中景": 3},
    )
    hits = {h.name: h for h in _vlm_hits(multi, cfg)}
    assert hits["紧张"].support_count == 3
    assert hits["紧张"].frame_count == 3
    assert hits["紧张"].status == "detected"           # 3/3 一致仍是 detected
    assert hits["中景"].support_count == 3

    weak = CaptionResult(
        mood=[], shot_scale="全景", frame_count=3, support={"景别:全景": 1},
    )
    hits = {h.name: h for h in _vlm_hits(weak, cfg)}
    assert hits["全景"].support_count == 1
    assert hits["全景"].status == "uncertain"          # 低于半数 -> 交人工看


def test_vlm_tags_carry_category_for_new_dimensions():
    cfg = Config()
    res = CaptionResult(mood=["中性"], crowd="双人", frame_count=1)
    categories = {h.name: h.category for h in _vlm_hits(res, cfg)}
    assert categories["中性"] == "情绪"
    assert categories["双人"] == "人群"


def test_multiframe_support_written_to_unit_tags(tmp_path):
    """多帧证据要真的落到 unit_tags.support_count/frame_count(不是只在内存里算)。"""
    from semantic_vault.models import TagHit

    db = Database(str(tmp_path / "e3.db"))
    asset_id = db.upsert_asset(AssetInfo(path="/v/c.mp4", name="c.mp4"))
    hits = [
        TagHit(name="紧张", source="vlm", category="情绪", support_count=3, frame_count=3),
        TagHit(name="全景", source="vlm", category="景别", support_count=2, frame_count=3),
        TagHit(name="一般素材", source="rule", category="规则用途"),
    ]
    unit_id = db.replace_units(asset_id, [_unit(0, hits=hits)])[0]
    rows = {
        str(r["name"]): (int(r["support_count"]), int(r["frame_count"]))
        for r in db.conn.execute(
            "SELECT t.name AS name, ut.support_count AS support_count, "
            "       ut.frame_count AS frame_count "
            "  FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id "
            " WHERE ut.unit_id = ? AND ut.support_count IS NOT NULL",
            (unit_id,),
        )
    }
    assert rows == {"紧张": (3, 3), "全景": (2, 3)}
    # 非 VLM 标签不填 0, 保持 NULL(0 会让人以为"分析了 0 帧")
    assert db.conn.execute(
        "SELECT COUNT(*) FROM unit_tags WHERE unit_id = ? AND source = 'rule' "
        "AND support_count IS NULL", (unit_id,)
    ).fetchone()[0] == 1
    db.close()


def test_mood_only_scope_writes_evidence_only_for_emotion():
    """vote_scope=mood: 只有情绪带 (support, frame_count), 其余 VLM 维度不写证据。"""
    res = CaptionResult(
        mood=["紧张"], shot_scale="中景", content="人物",
        support={"情绪:紧张": 2}, frame_count=3,
    )
    hits = {h.name: h for h in _vlm_hits(res, Config())}
    assert (hits["紧张"].support_count, hits["紧张"].frame_count) == (2, 3)
    assert hits["紧张"].status == "detected"        # 2/3 不低于半数
    assert (hits["中景"].support_count, hits["中景"].frame_count) == (None, None)
    assert (hits["人物"].support_count, hits["人物"].frame_count) == (None, None)
