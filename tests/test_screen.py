"""画面判定: 广告词 / 文字卡几何 / 文字量三档 / 贴底字幕带 / 空数据降级。"""
import json

import pytest

from semantic_vault import ads, screen
from semantic_vault.config import ScreenConfig


def _line(text="", x=0.1, y=0.1, w=0.4, h=0.06):
    """行框: 左上角 + 宽高(与 textfacts 契约一致, y 向下)。"""
    return {"text": text, "x": x, "y": y, "w": w, "h": h}


def _frames(*frames):
    """每帧给一组行 → ocr_frames JSON。"""
    return json.dumps(
        {"v": 1, "frames": [{"t": float(i), "lines": list(lines)} for i, lines in enumerate(frames)]},
        ensure_ascii=False,
    )


def _judge(frames, text_score=None, cfg=None):
    return screen.judge(_frames(*frames), text_score, cfg or ScreenConfig())


# ---- 广告 ----

def test_strong_word_alone_is_ad():
    verdict = _judge([[_line("澳门XX娱乐城 首存送彩金")]])
    assert verdict.is_ad
    assert "娱乐城" in verdict.ad_hits
    assert "首存" in verdict.ad_hits


def test_one_weak_word_is_not_enough():
    verdict = _judge([[_line("扫码关注我们")]])
    assert not verdict.is_ad
    assert verdict.ad_hits == "扫码"      # 命中项照记, 但不够判广告


def test_two_distinct_weak_words_are_ad():
    verdict = _judge([[_line("扫码领取优惠")]])
    assert verdict.is_ad
    assert {"扫码", "领取", "优惠"} <= set(verdict.ad_hits.split("、"))


def test_weak_words_are_joined_across_frames():
    cfg = ScreenConfig(ad_weak_need=2)
    verdict = screen.judge(
        _frames([_line("优惠券")], [_line("请扫码")]), None, cfg
    )
    assert verdict.is_ad


def test_loose_patterns_do_not_count():
    """电话/通用联系方式在 OCR 文本上误报太多, 不参与画面判定。"""
    verdict = _judge([[_line("linE DIRECTORS 13812345678")]])
    assert not verdict.is_ad
    assert verdict.ad_hits == ""


def test_high_precision_pattern_is_evidence():
    verdict = _judge([[_line("详情 www.example-bet.com")]])
    assert not verdict.is_ad                     # 一条证据还不够
    # url 已含域名, 只记一条证据(否则一个网址单独就能凑够 ad_weak_need)
    assert verdict.ad_hits == "url:www.example-bet.com"
    assert _judge([[_line("详情 www.example-bet.com 优惠")]]).is_ad


def test_no_words_no_hits():
    verdict = _judge([[_line("一只鸟飞过森林")]])
    assert not verdict.is_ad
    assert verdict.ad_hits == ""


def test_ad_weak_need_is_configurable():
    cfg = ScreenConfig(ad_weak_need=3)
    assert not screen.judge(_frames([_line("扫码领取")]), None, cfg).is_ad
    assert screen.judge(_frames([_line("扫码领取 点击官网")]), None, cfg).is_ad


def test_weak_words_have_no_substring_pairs():
    """弱词互为子串会让一个词凑成两条证据(「注册」⊂「免费注册」)。"""
    for word in ads.WEAK_WORDS:
        others = [other for other in ads.WEAK_WORDS if other != word]
        assert not any(word in other for other in others), word


# ---- 文字卡 ----

def test_centered_short_lines_are_text_card():
    lines = [
        _line("导演", x=0.42, y=0.30, w=0.16),
        _line("张三", x=0.44, y=0.40, w=0.12),
    ]
    verdict = _judge([lines, lines, lines])
    assert verdict.text_card


def test_text_card_needs_half_the_frames():
    card = [_line("导演", x=0.42, y=0.30, w=0.16), _line("张三", x=0.44, y=0.40, w=0.12)]
    normal = [_line("这是一行铺满画面的正文，宽度很大", x=0.05, y=0.4, w=0.9)]
    assert not _judge([card, normal, normal]).text_card
    assert _judge([card, card, normal]).text_card


def test_wide_line_is_not_a_card():
    wide = [_line("铺满宽度的一行正文", x=0.02, y=0.4, w=0.95)]
    assert not _judge([wide, wide]).text_card


def test_bottom_subtitle_is_not_a_card():
    # 单行贴底字幕: 中心 y 0.93 超出字卡范围(0.25~0.75)
    sub = [_line("台词字幕", x=0.2, y=0.9, w=0.6)]
    assert not _judge([sub, sub]).text_card


def test_empty_frames_are_not_a_card():
    assert not _judge([[], []]).text_card


def test_known_title_card_content_is_a_card():
    """content=title_card 是弱证据: 有字时采信(单行大字标题卡几何会放过)。"""
    wide = [_line("标题卡", x=0.02, y=0.3, w=0.95)]
    assert not _judge([wide]).text_card
    verdict = screen.judge(_frames(wide), None, ScreenConfig(), content="title_card")
    assert verdict.text_card and verdict.text_lines == 1


# ---- 文字量 ----

def test_text_level_none_sparse_dense():
    assert _judge([[]]).text_level == "none"
    assert _judge([[_line()]]).text_level == "sparse"
    many = [_line(y=0.05 * i, h=0.04) for i in range(8)]
    assert _judge([many]).text_level == "dense"


def test_text_score_can_make_dense():
    cfg = ScreenConfig(text_score_dense=0.18)
    assert screen.judge(_frames([[]]), 0.2, cfg).text_level == "dense"
    assert screen.judge(_frames([[]]), 0.1, cfg).text_level == "none"


def test_text_level_is_configurable():
    cfg = ScreenConfig(text_lines_dense=12)
    assert _judge([[_line(y=0.03 * i, h=0.02) for i in range(8)]], cfg=cfg).text_level == "sparse"


# ---- 贴底字幕带 ----

def test_subtitle_band_median_of_bottom_lines():
    # 贴底行顶边 0.88 → 要裁 0.12; 另一帧 0.90 → 0.10; 中位数 0.11
    a = [_line("台词", x=0.2, y=0.88, w=0.6)]
    b = [_line("台词", x=0.2, y=0.90, w=0.6)]
    c = [_line("台词", x=0.2, y=0.88, w=0.6)]
    verdict = _judge([a, b, c])
    assert verdict.has_subtitle
    assert verdict.subtitle_band == pytest.approx(0.12, abs=1e-3)


def test_subtitle_band_needs_half_the_frames():
    hit = [_line("台词", x=0.2, y=0.88, w=0.6)]
    miss = [_line("正文", x=0.2, y=0.3, w=0.6)]
    assert not _judge([hit, miss, miss]).has_subtitle


def test_subtitle_band_floor_and_ceiling():
    tiny = [_line("字幕", x=0.2, y=0.99, w=0.6, h=0.005)]
    assert not _judge([tiny, tiny]).has_subtitle      # 太小不值得裁
    huge = [_line("字幕", x=0.2, y=0.70, w=0.6, h=0.2)]
    assert _judge([huge, huge]).subtitle_band == pytest.approx(0.25)


def test_band_zero_when_no_bottom_text():
    verdict = _judge([[_line("正文", x=0.2, y=0.3, w=0.6)]])
    assert verdict.subtitle_band == 0.0
    assert not verdict.has_subtitle


def test_two_line_subtitle_counts():
    lines = [
        _line("第一行台词", x=0.2, y=0.86, w=0.6),
        _line("第二行台词", x=0.2, y=0.91, w=0.6),
    ]
    assert _judge([lines, lines]).has_subtitle


def test_credits_block_is_not_subtitle():
    """底部 5 行整块文字是演职员表/片尾名单，不是字幕；底部裁切带仍然要保留。"""
    credits = [_line("演员表", x=0.2, y=0.78 + 0.04 * i, w=0.5, h=0.03) for i in range(5)]
    verdict = _judge([credits, credits])
    assert verdict.subtitle_band > 0
    assert not verdict.has_subtitle
    assert verdict.text_lines == 5


# ---- 降级 ----

def test_empty_or_broken_frames_are_unjudged():
    cfg = ScreenConfig()
    assert screen.judge("", None, cfg).version == 0
    assert screen.judge("{not json", None, cfg).version == 0
    assert screen.judge('{"v": 1}', None, cfg).version == 0


def test_version_follows_config():
    assert _judge([[]]).version == ScreenConfig().version
    assert _judge([[]], cfg=ScreenConfig(version=7)).version == 7


def test_title_card_content_without_any_text_is_not_a_card():
    """content='title_card' 单独用会把实拍镜头判成字卡(全库 624/788 一条 OCR 行都没有)。"""
    assert not screen.judge(_frames([], []), None, ScreenConfig(), content="title_card").text_card
    # 有字但几何不成立(铺满宽度的正文)仍按弱证据算字卡: 保留"一行大字标题卡"的召回
    wide = [_line("标题卡", x=0.02, y=0.3, w=0.95)]
    assert screen.judge(_frames(wide), None, ScreenConfig(), content="title_card").text_card
