"""统一检索: 三类媒体共用一套表, 支持 kind 过滤与 OCR 命中。"""
import numpy as np

from semantic_vault import clap
from semantic_vault.config import ClapConfig, embedding_key
from semantic_vault.db import Database
from semantic_vault.models import (
    AssetInfo, MediaUnit, UnitFeatures, UnitResult, UnitTags, tag_hits,
)


def _unit(idx, start=None, end=None, desc="", ocr_text="", tags=None, kind="video"):
    return UnitResult(
        unit=MediaUnit(index=idx, start_time=start, end_time=end),
        tags=UnitTags(),
        features=UnitFeatures(brightness=100.0),
        hits=tag_hits(tags or [], "cv"),
        description=desc,
        description_source="vlm" if desc else "",
        ocr_text=ocr_text,
    )


def _setup(tmp_path):
    db = Database(str(tmp_path / "m.db"))
    video = db.upsert_asset(AssetInfo(path="/v/v.mp4", name="v.mp4", kind="video", duration=10))
    db.replace_units(video, [
        _unit(0, 0, 2, "夜晚森林里独自散步"),
        _unit(1, 2, 6, "热闹的城市街头"),
    ])
    audio = db.upsert_asset(AssetInfo(path="/a/bgm.mp3", name="bgm.mp3", kind="audio", duration=30))
    db.replace_units(audio, [
        _unit(0, 0, 30, "时长 30.0s / BPM 90", tags=["背景音乐", "中速"]),
    ])
    image = db.upsert_asset(AssetInfo(path="/i/poster.jpg", name="poster.jpg", kind="image"))
    db.replace_units(image, [
        _unit(0, None, None, "深色电影海报", ocr_text="夜上海 2026", tags=["文字"]),
    ])
    return db, video, audio, image


def test_kind_filter(tmp_path):
    db, video, audio, image = _setup(tmp_path)
    assert {r["id"] for r in db.search_units(kind="video")} == {1, 2}
    assert [r["asset_id"] for r in db.search_units(kind="audio")] == [audio]
    assert [r["asset_id"] for r in db.search_units(kind="image")] == [image]
    assert db.search_units("森林", kind="video")[0]["idx"] == 0
    assert db.search_units("森林", kind="audio") == []
    db.close()


def test_kind_and_tag_filter(tmp_path):
    db, _, audio, _ = _setup(tmp_path)
    rows = db.search_units(kind="audio", tag="背景音乐")
    assert len(rows) == 1 and rows[0]["asset_id"] == audio
    assert db.search_units(kind="video", tag="背景音乐") == []
    db.close()


def test_ocr_text_search(tmp_path):
    db, _, _, image = _setup(tmp_path)
    rows = db.search_units("夜上海")
    assert [r["asset_id"] for r in rows] == [image]
    # 单字走 LIKE 兜底, OCR 文本同样命中
    assert [r["asset_id"] for r in db.search_units("海")] == [image]
    db.close()


def test_duration_filter_skips_images(tmp_path):
    db, video, audio, _ = _setup(tmp_path)
    rows = db.search_units(min_duration=1.0)
    assert {r["asset_id"] for r in rows} == {video, audio}   # 图片无时长, 被排除
    assert all(r["duration"] is not None for r in rows)
    db.close()


def test_list_assets_by_kind(tmp_path):
    db, _, audio, _ = _setup(tmp_path)
    assert [a["id"] for a in db.list_assets(kind="audio")] == [audio]
    assert db.list_assets(kind="image")[0]["unit_count"] == 1
    db.close()


def test_ocr_hit_ranks_below_description_hit(tmp_path):
    # bm25 权重按列序对齐: 描述 1.0 / 标签 1.0 / OCR 0.6。
    # 若权重错位(0.6 落到 tags_text), 两个单元得分相同会按 rowid 排序, OCR 反而在前。
    db = Database(str(tmp_path / "w.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/v.mp4", name="v.mp4", kind="video", duration=4))
    db.replace_units(vid, [
        _unit(0, 0, 1, ocr_text="森林"),     # 只有 OCR 命中
        _unit(1, 1, 2, "森林"),              # 描述命中(与上一行等长, 排除长度归一化干扰)
        _unit(2, 2, 3, "城市夜景"),
        _unit(3, 3, 4, "海浪沙滩"),
        _unit(4, 4, 5, "雪原日出"),
    ])
    rows = db.search_units("森林", limit=5)
    assert [r["idx"] for r in rows] == [1, 0]
    db.close()


def test_list_units_carries_kind_and_asset(tmp_path):
    # export 直接输出 list_units 的行, 所以这里必须带 kind / asset 字段
    db, video, _, _ = _setup(tmp_path)
    row = db.list_units(video)[0]
    assert row["kind"] == "video"
    assert row["asset_name"] == "v.mp4"
    assert row["asset_path"] == "/v/v.mp4"
    db.close()


def test_embedding_roundtrip_and_text_search(tmp_path, monkeypatch):
    db, video, audio, image = _setup(tmp_path)
    cfg = ClapConfig(min_score=0.1)
    key = embedding_key(cfg)          # 向量口径键 = 模型 + 窗口聚合方式
    vec_a = np.array([1.0, 0.0], dtype=np.float32)
    vec_b = np.array([0.0, 1.0], dtype=np.float32)
    db.upsert_embedding(
        db.list_units(audio)[0]["id"], key, "1", 2, vec_a.tobytes()
    )
    db.upsert_embedding(
        db.list_units(image)[0]["id"], key, "1", 2, vec_b.tobytes()
    )

    stored = {uid: np.frombuffer(blob, dtype=np.float32).tolist()
              for uid, dim, blob in db.iter_embeddings(key)}
    assert len(stored) == 2

    monkeypatch.setattr(clap, "text_embedding", lambda pack, text: np.array([1.0, 0.0], dtype=np.float32))
    rows = clap.search_units(db, "悬疑", {"fake": True}, cfg, limit=5)
    assert [r["asset_id"] for r in rows] == [audio]
    db.close()
