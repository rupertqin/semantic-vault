"""音频用途判定: 类内聚合、margin 闸门、目录映射(纯向量, 不加载模型)。"""
import numpy as np
import pytest

from semantic_vault import role


def _features(spec, dim=4):
    """spec: [(用途, 该类某条提示词的相似度)] -> 文本向量矩阵 + 用途标注。

    音频向量固定为 ``[1, 0, 0, 0]``, 所以文本向量第一维就是余弦分数,
    单测不需要真的跑 CLAP。
    """
    vec = np.zeros(dim, dtype=np.float32)
    vec[0] = 1.0
    feats = []
    owners = []
    for owner, score in spec:
        row = np.zeros(dim, dtype=np.float32)
        row[0] = float(score)
        feats.append(row)
        owners.append(owner)
    return vec, np.asarray(feats, dtype=np.float32), owners


def test_class_takes_max_over_prompts():
    vec, feats, owners = _features(
        [("music", 0.10), ("music", 0.55), ("sfx", 0.20), ("sfx", 0.30)]
    )
    verdict = role.classify(vec, feats, owners, min_score=0.15, min_margin=0.02)
    assert verdict.role == "music"
    assert verdict.score == pytest.approx(0.55, abs=1e-4)
    assert verdict.scores["sfx"] == pytest.approx(0.30, abs=1e-4)
    assert verdict.margin == pytest.approx(0.25, abs=1e-4)
    assert verdict.needs_review is False


def test_small_margin_needs_review():
    # 前两名只差 0.01 -> 不可靠, 交人工核对而不是硬判
    vec, feats, owners = _features([("music", 0.40), ("sfx", 0.39)])
    verdict = role.classify(vec, feats, owners, min_score=0.15, min_margin=0.03)
    assert verdict.role == "music"
    assert verdict.second == "sfx"
    assert verdict.needs_review is True


def test_low_score_needs_review():
    vec, feats, owners = _features([("music", 0.12), ("sfx", 0.05)])
    verdict = role.classify(vec, feats, owners, min_score=0.15, min_margin=0.02)
    assert verdict.needs_review is True


def test_missing_vector_is_unknown():
    verdict = role.classify(None, None, [], min_score=0.15, min_margin=0.02)
    assert verdict.role == role.UNKNOWN_ROLE
    assert verdict.needs_review is True
    assert role.target_dir(verdict) == role.REVIEW_DIR


def test_dimension_mismatch_raises():
    vec = np.zeros(4, dtype=np.float32)
    feats = np.zeros((2, 5), dtype=np.float32)
    with pytest.raises(role.RoleError):
        role.score_vector(vec, feats, ["music", "sfx"])


def test_flatten_prompts_skips_blank_and_keeps_order():
    texts, owners = role.flatten_prompts(
        {"music": ["a", " ", "b"], "sfx": ["c"]}
    )
    assert texts == ["a", "b", "c"]
    assert owners == ["music", "music", "sfx"]


def test_flatten_empty_prompts_raises():
    with pytest.raises(role.RoleError):
        role.flatten_prompts({"music": ["  "]})


def test_target_dir_follows_role_and_override():
    vec, feats, owners = _features([("music", 0.60), ("sfx", 0.10)])
    verdict = role.classify(vec, feats, owners, min_score=0.15, min_margin=0.02)
    assert role.target_dir(verdict) == "music"
    # 人工指定优先于判定结果
    assert role.target_dir(verdict, role_override="sfx") == "sfx"
    # 未知用途落到待核对
    assert role.target_dir(verdict, role_override="nope") == role.REVIEW_DIR


def test_role_label_is_chinese_display_name():
    # 目录名用英文, 展示名仍是中文
    assert role.role_label("music") == "配乐"
    assert role.role_label("") == "未判定"
    assert role.role_label(role.UNKNOWN_ROLE) == "未判定"
