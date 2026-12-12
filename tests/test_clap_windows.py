"""多窗口编码与投票: 窗口铺开、向量聚合口径、投票升降级。"""

import numpy as np

from semantic_vault.clap import LabelHit, _pool, apply_votes, window_ranges
from semantic_vault.config import ClapConfig, embedding_key


def _hit(name: str, dim: str, status: str = "detected", score: float = 0.4) -> LabelHit:
    return LabelHit(name=name, score=score, dimension=dim, status=status)


# ---- 窗口铺开 ----

def test_short_audio_stays_single_window():
    assert window_ranges(5.0, 30.0, 4) == [(0.0, 5.0)]
    assert window_ranges(30.0, 30.0, 4) == [(0.0, 30.0)]


def test_long_audio_covers_head_and_tail():
    """97 秒的曲子必须看到尾段 —— 只看前 30 秒是原来最大的盲区。"""
    wins = window_ranges(97.0, 30.0, 4)
    assert len(wins) == 4
    assert wins[0][0] == 0.0
    assert wins[-1][1] == 97.0
    for start, end in wins:
        assert end - start <= 30.0 + 1e-9
        assert start >= 0.0


def test_window_count_is_capped():
    wins = window_ranges(600.0, 30.0, 4)
    assert len(wins) == 4
    assert wins[-1][1] == 600.0


def test_single_window_mode_keeps_old_behaviour():
    """max_windows=1 时退回"只看开头", 便于对照/省算力。"""
    assert window_ranges(97.0, 30.0, 1) == [(0.0, 30.0)]


# ---- 向量聚合口径 ----

def test_pool_is_mean_then_l2_normalized():
    """ADR 0004: 余弦 = 点积, 聚合后必须仍是单位向量。"""
    vecs = [np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)]
    pooled = _pool(vecs)
    assert np.isclose(np.linalg.norm(pooled), 1.0)
    assert np.allclose(pooled, [0.70710677, 0.70710677], atol=1e-6)


def test_pool_single_and_empty():
    one = np.array([0.6, 0.8], dtype=np.float32)
    assert _pool([one]) is one
    assert _pool([]) is None


def test_embedding_key_encodes_window_policy():
    a = embedding_key(ClapConfig(max_windows=4))
    b = embedding_key(ClapConfig(max_windows=1))
    assert a.endswith("@window30x4") and "clap" in a
    assert a != b            # 换窗口策略即换键, 旧向量不会被静默混算


# ---- 投票 ----

def test_global_dimension_needs_majority_of_windows():
    windows = [
        [_hit("钢琴", "乐器"), _hit("撞击", "事件")],
        [_hit("钢琴", "乐器")],
        [_hit("鼓点", "乐器"), _hit("撞击", "事件")],
    ]
    hits = [_hit("钢琴", "乐器"), _hit("鼓点", "乐器"), _hit("撞击", "事件")]
    status = {h.name: h.status for h in apply_votes(hits, windows, ["事件", "结构"])}
    assert status["钢琴"] == "detected"      # 2/3 窗口都有
    assert status["鼓点"] == "uncertain"     # 只在 1 个窗口出现, 不能当全局属性
    assert status["撞击"] == "detected"      # 局部维度: 出现即可


def test_local_dimension_rejects_averaging_artifact():
    windows = [[_hit("钢琴", "乐器")], [_hit("钢琴", "乐器")]]
    hits = [LabelHit(name="爆炸", score=0.31, dimension="事件", status="detected")]
    assert apply_votes(hits, windows, ["事件"])[0].status == "uncertain"


def test_agreement_promotes_uncertain_to_confirmed():
    windows = [[_hit("钢琴", "乐器")], [_hit("钢琴", "乐器")], [_hit("钢琴", "乐器")]]
    hits = [LabelHit(name="钢琴", score=0.35, dimension="乐器", status="uncertain")]
    assert apply_votes(hits, windows, [])[0].status == "confirmed"


def test_single_window_is_left_alone():
    hits = [LabelHit(name="钢琴", score=0.35, dimension="乐器", status="uncertain")]
    assert apply_votes(hits, [[_hit("钢琴", "乐器")]], []) == hits
