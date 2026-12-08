"""CLAP 分维度标签: 配置归一 + 维度内排名 + 维度落库。

不加载模型: ``tag_labels`` 只做矩阵乘法, 所以用「手工构造的文本向量矩阵」就能
断言排名行为(第一个特征轴上直接写好期望的相似度)。
"""
import numpy as np
import pytest

from semantic_video import clap
from semantic_video.config import (
    DEFAULT_CLAP_DIMENSIONS,
    DEFAULT_CLAP_LABELS,
    ClapConfig,
    Config,
    clap_dimensions,
)
from semantic_video.db import Database
from semantic_video.models import AssetInfo, MediaUnit, TagHit, UnitFeatures, UnitResult, UnitTags
from semantic_video.pipeline import _audio_unit_tags

_VEC = np.array([1.0, 0.0], dtype=np.float32)


def _make_pack(
    labels: dict,
    dimensions: dict | None = None,
    top_k: int = 2,
    min_score: float = 0.20,
    min_margin: float = 0.0,
) -> clap.ClapPack:
    cfg = ClapConfig(
        labels=labels, top_k=top_k, min_score=min_score, min_margin=min_margin
    )
    if dimensions is not None:
        cfg.dimensions = dimensions
    dims = tuple(clap_dimensions(cfg))
    _texts, rows = clap._build_rows(dims)
    return clap.ClapPack(
        model=None, processor=None, device="cpu", dims=dims, rows=tuple(rows)
    )


def _feats(sims: list[float]) -> np.ndarray:
    """每行在第一个特征轴上放期望相似度; 与 _VEC 点积即为该值。"""
    mat = np.zeros((len(sims), 2), dtype=np.float32)
    mat[:, 0] = sims
    return mat


# ---- 配置归一 ----

def test_default_dimensions():
    """默认词库: 全部维度都有参数, 每个维度每个标签的提示词条数相等。"""
    cfg = Config().audio.clap
    dims = clap_dimensions(cfg)
    names = [d.name for d in dims]
    assert names == [
        "用途", "来源", "事件", "乐器", "风格",
        "质感", "节奏", "结构", "情绪", "人声特征",
    ]
    for dim in dims:
        assert dim.tags, dim.name
        counts = {len(v) for v in dim.tags.values()}
        # 分数取 max: 同一维度内措辞多的标签会系统性占便宜, 必须对齐
        assert len(counts) == 1, f"{dim.name} 的标签措辞条数不一致: {counts}"
        knobs = DEFAULT_CLAP_DIMENSIONS[dim.name]
        assert dim.top_k == knobs["top_k"]
        assert dim.min_score == knobs["min_score"]


def test_flat_labels_stay_single_dimension():
    """旧的扁平写法: 归一成单维度「音频」, 行为与改造前一致。"""
    dims = clap_dimensions(
        ClapConfig(labels={"雨声": "rain", "风声": "wind"}, top_k=3, min_score=0.31)
    )
    assert len(dims) == 1
    assert dims[0].name == "音频"
    assert dims[0].top_k == 3
    assert dims[0].min_score == 0.31
    assert dims[0].tags == {"雨声": ("rain",), "风声": ("wind",)}


def test_nested_labels_accept_list_prompts():
    dims = clap_dimensions(
        ClapConfig(labels={"来源": {"雨声": ["rain falling", "downpour"]}})
    )
    assert dims[0].tags["雨声"] == ("rain falling", "downpour")


def test_dimension_override_merges_with_defaults():
    """YAML 只覆盖一个维度时, 其他维度仍用 DEFAULT_CLAP_DIMENSIONS 的参数。"""
    cfg = ClapConfig()
    cfg.dimensions = {"质感": {"enabled": False}, "事件": {"min_score": 0.35}}
    dims = {d.name: d for d in clap_dimensions(cfg)}
    assert "质感" not in dims
    assert dims["事件"].min_score == 0.35
    assert dims["事件"].top_k == DEFAULT_CLAP_DIMENSIONS["事件"]["top_k"]
    assert dims["乐器"].min_score == DEFAULT_CLAP_DIMENSIONS["乐器"]["min_score"]


def test_invalid_entries_are_skipped():
    dims = clap_dimensions(
        ClapConfig(labels={"来源": {"雨声": 123, "风声": "wind"}, "坏了": "x"})
    )
    assert [d.name for d in dims] == ["来源"]
    assert dims[0].tags == {"风声": ("wind",)}


def test_empty_labels():
    assert clap_dimensions(ClapConfig(labels={})) == []


def test_default_labels_are_pure_english():
    """提示词必须是英文(ADR 0004: 中文查询明显退化), 中文字符只允许出现在标签名里。"""
    for dim, tags in DEFAULT_CLAP_LABELS.items():
        for name, prompts in tags.items():
            assert name.strip() == name and name, dim
            for prompt in prompts:
                assert prompt.isascii(), f"{dim}/{name}: {prompt}"


# ---- 维度内排名 ----

def _two_dim_pack(**kwargs) -> clap.ClapPack:
    labels = {
        "乐器": {"钢琴": "piano", "吉他": "guitar"},
        "情绪": {"紧张": "tense", "宁静": "calm"},
    }
    dimensions = {
        "乐器": {"top_k": 1, "min_score": 0.20, "min_margin": 0.0},
        "情绪": {"top_k": 1, "min_score": 0.20, "min_margin": 0.0},
    }
    dimensions.update(kwargs)
    return _make_pack(labels, dimensions)


def test_dimensions_do_not_compete_for_slots():
    """核心回归: 全局 top_k 时「吉他 0.30」会挤掉「紧张 0.29」; 分维度各出一个。"""
    pack = _two_dim_pack()
    pack.text_features = _feats([0.31, 0.30, 0.29, 0.05])
    hits = clap.tag_labels(pack, _VEC)
    assert [(h.dimension, h.name) for h in hits] == [("乐器", "钢琴"), ("情绪", "紧张")]


def test_per_dimension_top_k_and_min_score():
    pack = _two_dim_pack(
        乐器={"top_k": 2, "min_score": 0.25, "min_margin": 0.0},
        情绪={"top_k": 1, "min_score": 0.30, "min_margin": 0.0},
    )
    pack.text_features = _feats([0.31, 0.30, 0.29, 0.05])
    hits = clap.tag_labels(pack, _VEC)
    # 乐器: 两个都过 0.25; 情绪: 0.29 < 0.30 -> 该维度为空, 不凑数
    assert [(h.name, h.score) for h in hits] == [("钢琴", 0.31), ("吉他", 0.30)]


def test_margin_gate_marks_uncertain():
    pack = _two_dim_pack(
        乐器={"top_k": 1, "min_score": 0.20, "min_margin": 0.02},
        情绪={"top_k": 1, "min_score": 0.20, "min_margin": 0.05},
    )
    pack.text_features = _feats([0.31, 0.05, 0.29, 0.27])
    hits = {h.name: h.status for h in clap.tag_labels(pack, _VEC)}
    assert hits["钢琴"] == "detected"      # 0.31 - 0.05 >= 0.02
    assert hits["紧张"] == "uncertain"     # 0.29 - 0.27 <  0.05


def test_multiple_prompts_take_max():
    pack = _make_pack(
        {"来源": {"雨声": ["light rain", "heavy downpour"], "风声": ["wind"]}},
        {"来源": {"top_k": 2, "min_score": 0.20, "min_margin": 0.0}},
    )
    pack.text_features = _feats([0.12, 0.41, 0.20])
    hits = clap.tag_labels(pack, _VEC)
    assert hits[0].name == "雨声"
    assert hits[0].score == 0.41


def _pair_pack() -> clap.ClapPack:
    """两个标签各两条措辞(同维度措辞数必须相等), 分差 0.02 < margin 0.05。"""
    return _make_pack(
        {"乐器": {"钢琴": ["piano soft", "piano loud"], "吉他": ["guitar clean", "guitar dirty"]}},
        {"乐器": {"top_k": 1, "min_score": 0.20, "min_margin": 0.05}},
    )


def test_prompt_agreement_confirms_thin_margin():
    """两条措辞都指向同一标签 -> 分差虽小也采信, 状态 confirmed(留痕)。"""
    pack = _pair_pack()
    pack.text_features = _feats([0.40, 0.39, 0.38, 0.10])
    hit = clap.tag_labels(pack, _VEC)[0]
    assert (hit.name, hit.status) == ("钢琴", "confirmed")
    assert hit.runner_up == "吉他"


def test_prompt_disagreement_stays_uncertain():
    """两条措辞各指一个标签 -> 分差小就只能是 uncertain。"""
    pack = _pair_pack()
    pack.text_features = _feats([0.40, 0.10, 0.10, 0.39])
    assert clap.tag_labels(pack, _VEC)[0].status == "uncertain"


def test_prompt_confirm_can_be_disabled():
    pack = _pair_pack()
    pack.text_features = _feats([0.40, 0.39, 0.38, 0.10])
    assert clap.tag_labels(pack, _VEC, prompt_confirm=False)[0].status == "uncertain"


def test_block_vetoes_and_reranks():
    """被实测事实否决的候选直接出局, 次名递补(而不是整维度作废)。"""
    pack = _make_pack(
        {"结构": {"渐入": ["fade in"], "循环": ["loop"]}},
        {"结构": {"top_k": 2, "min_score": 0.20, "min_margin": 0.0}},
    )
    pack.text_features = _feats([0.40, 0.38])
    assert [h.name for h in clap.tag_labels(pack, _VEC)] == ["渐入", "循环"]
    blocked = clap.tag_labels(pack, _VEC, lambda dim, tag: tag == "渐入")
    assert [h.name for h in blocked] == ["循环"]


def test_all_blocked_returns_nothing():
    pack = _make_pack(
        {"结构": {"渐入": ["fade in"], "循环": ["loop"]}},
        {"结构": {"top_k": 2, "min_score": 0.20, "min_margin": 0.0}},
    )
    pack.text_features = _feats([0.40, 0.38])
    assert clap.tag_labels(pack, _VEC, lambda dim, tag: True) == []


def test_empty_dimension_returns_nothing():
    pack = _make_pack(
        {"质感": {"金属感": "metallic"}},
        {"质感": {"top_k": 1, "min_score": 0.5, "min_margin": 0.0}},
    )
    pack.text_features = _feats([0.3])
    assert clap.tag_labels(pack, _VEC) == []


def test_vector_dimension_mismatch_is_safe():
    pack = _two_dim_pack()
    pack.text_features = _feats([0.31, 0.30, 0.29, 0.05])
    assert clap.tag_labels(pack, np.zeros(7, dtype=np.float32)) == []


# ---- 落库与用途判定 ----

def test_audio_class_ignores_content_dimensions():
    """内容维度(乐器)不参与用途分类: 只有 type_labels 里的「用途」词才算。"""
    cfg = Config().audio.clap
    hits = [
        clap.LabelHit(name="钢琴", score=0.3, dimension="乐器"),
        clap.LabelHit(name="紧张", score=0.29, dimension="情绪"),
    ]
    assert _audio_unit_tags(hits, cfg).audio == "unknown"
    hits.append(clap.LabelHit(name="背景音乐", score=0.25, dimension="用途"))
    assert _audio_unit_tags(hits, cfg).audio == "music"


def test_tag_category_persisted(tmp_path):
    db = Database(str(tmp_path / "cat.db"))
    rows = db.list_tags()
    # 默认词库的每个标签: 落库类别应等于它的维度名。
    # ADR 0008 之后同名标签在视觉维度也有一行(如「人群」= video.crowd), 所以要按
    # audio.* 维度取, 不能按全局名称取。
    audio = {
        (str(t["dimension_key"]), str(t["name"])): t["category"]
        for t in rows
        if str(t["dimension_key"]).startswith("audio.")
    }
    categories = {str(t["name"]): t["category"] for t in rows if str(t["dimension_key"]).startswith("audio.")}
    from semantic_video.config import dimension_key

    for dim, tags in DEFAULT_CLAP_LABELS.items():
        for name in tags:
            assert categories[name] == dim
            assert (dimension_key(dim, "audio"), name) in audio

    aid = db.upsert_asset(AssetInfo(path="/a/x.m4a", name="x.m4a", kind="audio"))
    ids = db.replace_units(
        aid,
        [UnitResult(
            unit=MediaUnit(index=0, start_time=0.0, end_time=3.0),
            tags=UnitTags(audio="music"),
            features=UnitFeatures(),
            hits=[
                TagHit(name="钢琴", source="clap", score=0.31,
                       model_name="m", category="乐器"),
                TagHit(name="自制怪标签", source="clap", score=0.24,
                       model_name="m", category="来源"),
            ],
        )],
    )
    detail = {t["name"]: t["category"] for t in db.unit_tags_detail([ids[0]])[ids[0]]}
    assert detail["钢琴"] == "乐器"
    assert detail["自制怪标签"] == "来源"   # 新标签直接按维度建, 不再落「其他」
    db.close()


def test_existing_other_category_is_upgraded(tmp_path):
    db = Database(str(tmp_path / "up.db"))
    aid = db.upsert_asset(AssetInfo(path="/a/y.m4a", name="y.m4a", kind="audio"))
    ids = db.replace_units(
        aid,
        [UnitResult(
            unit=MediaUnit(index=0, start_time=0.0, end_time=1.0),
            tags=UnitTags(audio="sfx"),
            features=UnitFeatures(),
        )],
    )
    unit_id = ids[0]
    db.add_unit_tags(unit_id, ["手工词"])          # 旧路径: 落「其他」
    cats = {t["name"]: t["category"] for t in db.list_tags()}
    assert cats["手工词"] == "其他"
    db.add_unit_tags(                              # 带维度名再写一次 -> 升级类别
        unit_id, [TagHit(name="手工词", source="clap", score=0.3, category="事件")]
    )
    cats = {t["name"]: t["category"] for t in db.list_tags()}
    assert cats["手工词"] == "事件"
    db.close()


@pytest.mark.parametrize("name", ["背景音乐", "音效", "环境音", "人声", "旁白"])
def test_type_labels_only_reference_use_dimension(name):
    assert name in DEFAULT_CLAP_LABELS["用途"]
