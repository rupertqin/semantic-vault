"""广告候选打分与区间聚合测试(纯逻辑, 不依赖 OCR/ffmpeg)。"""
from semantic_vault import ads


def test_match_text_strong_keywords():
    matched, score = ads.match_text("百家乐 首存100% 日赚5000")
    assert "百家乐" in matched
    assert "首存" in matched
    assert score >= 3.0


def test_match_text_place_names_are_weak():
    # 地名/品牌单独出现不该直接判广告(纪录片里很常见)
    matched, score = ads.match_text("游客在澳门参观葡京酒店")
    assert score < 1.0


def test_match_text_negative():
    matched, score = ads.match_text("一只鸟飞过森林，阳光很好")
    assert matched == []
    assert score == 0.0


def test_match_text_patterns():
    matched, score = ads.match_text("访问 www.bet365-cn.com 或联系 +60 12-345 6789")
    assert any(m.startswith("url:") for m in matched)
    assert any(m.startswith("domain:") for m in matched)
    assert any(m.startswith("phone:") for m in matched)
    assert score >= 1.8


def test_match_text_contact_and_invite():
    matched, _ = ads.match_text("TG:@bocai888 邀请码 A1B2C3")
    assert any(m.startswith("contact:") for m in matched)
    assert any(m.startswith("invite:") for m in matched)


def test_caption_clues_are_weak_evidence():
    hits = ads.caption_clues([(5.0, "画面是一张博彩广告海报")])
    assert len(hits) == 1
    assert hits[0].score < 1.0  # 单独不足以形成候选


def test_aggregate_merges_nearby_hits():
    hits = [
        ads.FrameHit(t=10.0, path="a", text="x", keywords=["博彩"], score=1.6),
        ads.FrameHit(t=12.0, path="b", text="y", keywords=["下注"], score=1.6),
    ]
    out = ads.aggregate(hits, gap=5.0, tail=2.0, min_duration=1.0)
    assert len(out) == 1
    assert out[0].start == 10.0
    assert out[0].end == 14.0
    assert set(out[0].keywords) == {"博彩", "下注"}


def test_aggregate_splits_far_hits():
    hits = [
        ads.FrameHit(t=10.0, path="a", text="x", score=1.0),
        ads.FrameHit(t=40.0, path="b", text="y", score=1.0),
    ]
    out = ads.aggregate(hits, gap=5.0, tail=2.0)
    assert len(out) == 2


def test_aggregate_snaps_to_cuts():
    hits = [ads.FrameHit(t=10.4, path="a", text="x", score=2.0)]
    out = ads.aggregate(hits, tail=2.0, cuts=[0.0, 10.0, 12.5, 30.0], snap=1.0)
    assert out[0].start == 10.0
    assert out[0].end == 12.5


def test_aggregate_ignores_zero_score():
    hits = [ads.FrameHit(t=10.0, path="a", text="x", score=0.0)]
    assert ads.aggregate(hits) == []


def test_aggregate_confidence_and_status():
    weak = ads.aggregate([ads.FrameHit(t=1.0, path="a", text="x", score=1.0)])
    assert weak[0].status == "needs_review"   # 单帧单线索 -> 待复核
    strong = ads.aggregate(
        [ads.FrameHit(t=1.0 + i, path="a", text="x", score=3.0) for i in range(4)]
    )
    assert strong[0].status == "detected"
    assert strong[0].confidence > weak[0].confidence


def test_aggregate_subtype():
    out = ads.aggregate([ads.FrameHit(t=1.0, path="a", text="x", keywords=["百家乐"], score=2.0)])
    assert out[0].subtype == "gambling"
    other = ads.aggregate([ads.FrameHit(t=1.0, path="a", text="x", keywords=["优惠"], score=2.0)])
    assert other[0].subtype == "unknown"


def test_nearest_timestamp():
    times = [0.0, 4.0, 8.0, 12.0]
    assert ads._nearest(times, 8.2, tol=1.0) == 8.0
    assert ads._nearest(times, 6.0, tol=1.0) is None
    assert ads._nearest([], 1.0) is None
