"""中文词汇检索(重叠双字 + FTS5 + 同义词 + 单字兜底)测试。"""
from semantic_vault import search
from semantic_vault.db import Database
from semantic_vault.models import (
    AssetInfo, MediaUnit, UnitFeatures, UnitResult, UnitTags, tag_hits,
)


def _scene(db, vid, idx, start, end, tags, description=""):
    return UnitResult(
        unit=MediaUnit(index=idx, start_time=start, end_time=end),
        tags=UnitTags(shot_type="static", content="b_roll", audio="music", pace="normal"),
        features=UnitFeatures(brightness=100.0),
        hits=tag_hits(tags),
        description=description,
        description_source="vlm" if description else "",
        description_model="test-model" if description else "",
    )


def _make_db(tmp_path):
    db = Database(str(tmp_path / "s.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_units(
        vid,
        [
            _scene(db, vid, 0, 0, 2, ["夜景", "孤独"], "夜晚森林里一个人独自散步"),
            _scene(db, vid, 1, 2, 6, ["风景", "有字幕"], "清晨的雾气弥漫在山谷"),
            _scene(db, vid, 2, 6, 12, ["人物", "城市"], "Snow mountain under blue sky"),
        ],
    )
    return db, vid


def test_tokenize_overlapping_bigrams():
    assert search.tokenize("夜晚森林") == ["夜晚", "晚森", "森林"]
    assert search.tokenize("夜") == ["夜"]
    assert search.tokenize("有字幕") == ["有字", "字幕"]


def test_tokenize_mixed_ascii():
    toks = search.tokenize("Snow Mountain 2024")
    assert toks == ["snow", "mountain", "2024"]


def test_tokens_dedup():
    assert search.tokenize("夜晚夜晚") == ["夜晚", "晚夜"]


def test_match_expr_and_or():
    # 带同义词的词会展开成 OR 组; 纯 ASCII 词保持单 token 表达式
    single = search.match_expr(["夜晚"])
    assert '"夜晚"' in single
    expr_and = search.match_expr(["孤独", "夜晚"], "AND")
    assert " AND " in expr_and
    expr_or = search.match_expr(["孤独", "夜晚"], "OR")
    assert " OR " in expr_or
    assert search.match_expr(["snow"]) == '"snow"'


def test_synonym_expansion():
    assert "独自" in search.expand("孤独")
    assert "孤独" in search.expand("独自")


def test_split_query_single_char_falls_back_to_like():
    fts_terms, like_terms = search.split_query("雾")
    assert fts_terms == []
    assert like_terms == ["雾"]
    fts_terms, like_terms = search.split_query("孤独 夜晚")
    assert fts_terms == ["孤独", "夜晚"]
    assert like_terms == []


def test_search_chinese_phrase(tmp_path):
    db, _ = _make_db(tmp_path)
    rows = db.search_units("孤独 夜晚")
    assert [r["idx"] for r in rows] == [0]
    db.close()


def test_search_single_char_like_fallback(tmp_path):
    db, _ = _make_db(tmp_path)
    rows = db.search_units("雾")
    assert [r["idx"] for r in rows] == [1]
    db.close()


def test_search_partial_tag(tmp_path):
    # 「字幕」应能命中标签「有字幕」(标签名也切了双字入索引)
    db, _ = _make_db(tmp_path)
    rows = db.search_units("字幕")
    assert [r["idx"] for r in rows] == [1]
    db.close()


def test_search_ascii(tmp_path):
    db, _ = _make_db(tmp_path)
    rows = db.search_units("snow")
    assert [r["idx"] for r in rows] == [2]
    db.close()


def test_search_synonym_matches(tmp_path):
    db, _ = _make_db(tmp_path)
    rows = db.search_units("独自")
    assert [r["idx"] for r in rows] == [0]
    db.close()


def test_search_structured_filters(tmp_path):
    db, _ = _make_db(tmp_path)
    rows = db.search_units(tag="人物")
    assert [r["idx"] for r in rows] == [2]
    rows = db.search_units(min_duration=5.0)
    assert [r["idx"] for r in rows] == [2]
    rows = db.search_units(max_duration=3.0)
    assert [r["idx"] for r in rows] == [0]
    rows = db.search_units(shot_type="static", limit=2)
    assert len(rows) == 2
    db.close()


def test_search_no_hit(tmp_path):
    db, _ = _make_db(tmp_path)
    assert db.search_units("不存在的词") == []
    db.close()


def test_reindex_search(tmp_path):
    db, _ = _make_db(tmp_path)
    db._conn.execute("DELETE FROM units_fts")
    db._conn.commit()
    assert db.search_units("森林") == []
    assert db.reindex_search() == 3
    assert [r["idx"] for r in db.search_units("森林")] == [0]
    db.close()


def test_delete_video_clears_fts(tmp_path):
    db, vid = _make_db(tmp_path)
    db.delete_asset(vid)
    left = db._conn.execute("SELECT COUNT(*) AS n FROM units_fts").fetchone()["n"]
    assert left == 0
    db.close()
