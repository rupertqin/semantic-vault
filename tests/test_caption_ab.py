"""A/B 实验的纯函数测试: 抽样确定性、指标、盲评表隐藏变体。"""
import csv
import json

import pytest

from semantic_vault import caption_ab as ab


def _rows(n_assets=4, per=3):
    rows = []
    uid = 1
    for aid in range(1, n_assets + 1):
        for i in range(per):
            rows.append({
                "id": uid, "asset_id": aid, "idx": i,
                "asset_name": f"a{aid}", "asset_kind": "video",
                "asset_path": f"/v/a{aid}.mp4",
                "start_time": 0.0, "end_time": 2.0,
            })
            uid += 1
    return rows


FULL_DESC = "场景：街头\n人物：无\n动作：行走\n叙事：平静"


def _record(unit_id, variant, *, mood=("中性",), valence=0.0, arousal=0.0,
            description=FULL_DESC, shot="中景", stratum="production",
            truncated=False, seconds=1.0):
    return {
        "unit_id": unit_id, "variant": variant, "stratum": stratum,
        "truncated": truncated, "seconds": seconds,
        "parsed": {
            "description": description, "mood": list(mood),
            "valence": valence, "arousal": arousal,
            "shot_scale": shot, "content": "人物", "crowd": "单人",
            "era": "当代", "usage": "叙事镜头", "objects": "无物件",
        },
    }


# ---- 抽样


def test_production_sample_is_deterministic_and_bounded():
    rows = _rows()
    a = ab.production_sample(rows, 5, seed=7)
    b = ab.production_sample(rows, 5, seed=7)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert len(a) == 5
    assert ab.production_sample(rows, 999, seed=0) == rows   # 超过池子时全取


def test_balanced_sample_covers_every_asset_first():
    rows = _rows(n_assets=6, per=4)
    picked = ab.balanced_sample(rows, 6, seed=0)
    assert {r["asset_id"] for r in picked} == {1, 2, 3, 4, 5, 6}
    assert len(picked) == 6


def test_balanced_sample_distributes_remainder_and_is_deterministic():
    rows = _rows(n_assets=3, per=10)
    a = ab.balanced_sample(rows, 12, seed=3)
    b = ab.balanced_sample(rows, 12, seed=3)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert len(a) == 12
    # 3 个资产各 1 条后, 余额按单元数(相等)比例分 -> 每个资产 4 条
    assert {r["asset_id"] for r in a} == {1, 2, 3}
    assert len({r["id"] for r in a}) == 12          # 不重复


def test_sample_units_splits_evenly():
    rows = _rows(n_assets=8, per=5)
    picked = ab.sample_units(rows, 10, seed=0)
    assert set(picked) == set(ab.STRATA)
    assert len(picked[ab.STRATUM_PRODUCTION]) == 5
    assert len(picked[ab.STRATUM_BALANCED]) == 5
    # 两层不重叠: 重叠会让「200 条配对单元」变成虚数, 同一条画面被两套分布重复计入
    prod = {r["id"] for r in picked[ab.STRATUM_PRODUCTION]}
    bal = {r["id"] for r in picked[ab.STRATUM_BALANCED]}
    assert not (prod & bal)
    assert len(prod | bal) == 10


# ---- 指标


def test_entropy():
    assert ab.entropy([]) == 0.0
    assert ab.entropy([10]) == 0.0
    assert ab.entropy([5, 5]) == pytest.approx(1.0)
    assert ab.entropy([8, 1, 1]) > 0.9


def test_field_count_caps_at_thirteen():
    full = _record(1, "base")["parsed"]
    assert ab.field_count(full) == 13
    assert ab.field_count({"description": "", "mood": []}) == 0


def test_example_reuse_counts_copied_values():
    records = [
        _record(1, "base", mood=["孤独"]),
        _record(2, "base", mood=["紧张"]),
        _record(1, "balanced", mood=["孤独"]),   # balanced 示例里没有「孤独」也能被统计
    ]
    base = ab.example_reuse(records, "base")
    assert base["孤独"] == pytest.approx(0.5)
    assert base["中景"] == pytest.approx(1.0)


def test_agreement_uses_mood_sets():
    base = [_record(1, "base", mood=["孤独"]), _record(2, "base", mood=["紧张"])]
    same = [_record(1, "x", mood=["孤独"]), _record(2, "x", mood=["欢乐"])]
    assert ab.agreement(base, same) == pytest.approx(0.5)


def test_axis_grid_marks_missing():
    records = [
        _record(1, "base", valence=-1.0, arousal=2.0),
        _record(2, "base", valence=None, arousal=None),
    ]
    grid = ab.axis_grid(records)
    assert grid["负面"]["高"] == 1
    assert grid["缺"]["缺"] == 1


def test_pearson_needs_variance_and_samples():
    assert ab.pearson([1, 2], [1, 2]) is None
    assert ab.pearson([1, 1, 1], [1, 2, 3]) is None
    assert ab.pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert ab.pearson([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


def test_variant_metrics_rates():
    records = [
        _record(1, "base"),
        _record(2, "base", description="", truncated=True),
    ]
    m = ab.variant_metrics(records, "base")
    assert m["n"] == 2
    assert m["complete_rate"] == pytest.approx(0.5)
    assert m["truncated_rate"] == pytest.approx(0.5)
    assert m["dropped_rate"] == pytest.approx(0.5)
    assert m["seconds"] == pytest.approx(1.0)


# ---- 盲评表


def test_blind_review_hides_variant(tmp_path):
    paired = {}
    for uid in range(1, 5):
        stratum = ab.STRATUM_PRODUCTION if uid <= 2 else ab.STRATUM_BALANCED
        paired[uid] = {
            variant: _record(uid, variant, stratum=stratum)
            for variant in ("base", "no_examples", "balanced")
        }
    review, key = ab.build_blind_review(paired, ("base", "no_examples", "balanced"))
    assert len(review) == 4 * 3
    assert "variant" not in review[0]              # 打分的人看不到版本号
    assert len(key) == len(review)
    assert {row["variant"] for row in key} == {"base", "no_examples", "balanced"}
    # 每个单元在盲评里出现 3 次(同一单元的三个版本都要能对比)
    from collections import Counter

    assert set(Counter(row["unit_id"] for row in review).values()) == {3}
    assert all(row["score"] == "" for row in review)

    review_path = tmp_path / "blind-review.csv"
    key_path = tmp_path / "blind-key.csv"
    ab._write_csv(str(review_path), review, ab._CSV_FIELDS)
    ab._write_csv(str(key_path), key, ("review_id", "unit_id", "variant"))
    with review_path.open(encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    assert "variant" not in header


def test_score_report_aggregates_and_ignores_blank(tmp_path):
    key_rows = [
        {"review_id": "r1", "unit_id": "1", "variant": "base"},
        {"review_id": "r2", "unit_id": "1", "variant": "balanced"},
        {"review_id": "r3", "unit_id": "2", "variant": "base"},
        {"review_id": "r4", "unit_id": "2", "variant": "balanced"},
    ]
    key_path = tmp_path / "key.csv"
    ab._write_csv(str(key_path), key_rows, ("review_id", "unit_id", "variant"))

    score_rows = [
        {"review_id": "r1", "score": "5", "fields_ok": "13", "stratum": "production"},
        {"review_id": "r2", "score": "3", "fields_ok": "11", "stratum": "production"},
        {"review_id": "r3", "score": "4", "fields_ok": "13", "stratum": "asset-balanced"},
        {"review_id": "r4", "score": "", "fields_ok": "12", "stratum": "asset-balanced"},
    ]
    score_path = tmp_path / "scores.csv"
    ab._write_csv(str(score_path), score_rows, ("review_id", "score", "fields_ok", "stratum"))

    out = ab.score_report(str(score_path), str(key_path), out_dir=str(tmp_path))
    text = open(out, encoding="utf-8").read()
    assert "base" in text and "balanced" in text
    assert "| base | 2 | 4.50" in text            # (5+4)/2
    assert "人工分 vs 字段完整数" in text


# ---- 结构 vs 词表: 两个完整率不能混为一谈


def test_line_complete_counts_lines_not_vocab():
    from semantic_vault.config import CAPTION_FIELDS

    raw = "\n".join(f"{k}：值" for k in CAPTION_FIELDS)
    assert ab.line_complete(raw) is True
    # 值不在词表里(物件：手机)行仍是齐的 -> 结构没问题, 只是解析不到
    parsed = _record(1, "base", mood=[])["parsed"]
    parsed["objects"] = ""
    assert ab.field_count(parsed) < 13
    assert ab.line_complete(raw) is True
    assert ab.line_complete("\n".join(f"{k}：值" for k in CAPTION_FIELDS[:-1])) is False


def test_variant_metrics_separates_line_rate_from_complete_rate():
    from semantic_vault.config import CAPTION_FIELDS

    full = "\n".join(f"{k}：值" for k in CAPTION_FIELDS)
    rec = _record(1, "base")
    rec["raw"] = full
    rec["parsed"]["objects"] = ""        # 模型说「手机」-> 解析丢弃
    m = ab.variant_metrics([rec], "base")
    assert m["line_rate"] == pytest.approx(1.0)
    assert m["complete_rate"] == pytest.approx(0.0)


# ---- --from-raw: 解析器修复后重算, 不重跑推理


def test_resummarize_reparses_raw_and_rewrites_reports(tmp_path):
    from semantic_vault.config import CAPTION_FIELDS

    # 原始输出里效价写成「中」: 旧解析器会判成 None, 当前解析器认别名 -> 0.0
    raw = "\n".join(
        ("效价：中" if k == "效价" else f"{k}：值") for k in CAPTION_FIELDS
    )
    raw_path = tmp_path / "raw.jsonl"
    rows = []
    for variant in ("base", "balanced"):
        for uid in (1, 2):
            rows.append({
                "stratum": "production" if uid == 1 else "asset-balanced",
                "unit_id": uid, "asset_id": uid, "asset": f"a{uid}",
                "asset_kind": "video", "idx": 0, "frame_time": 1.0,
                "variant": variant, "model": "m", "max_tokens": 420,
                "image_size": 640, "truncated": False, "frame_count": 1,
                "support": {}, "seconds": 1.0, "raw": raw,
                "parsed": {"description": "旧解析", "mood": [],
                           "valence": None, "arousal": None,
                           "shot_scale": "", "content": "", "crowd": "",
                           "era": "", "usage": "", "objects": ""},
            })
    raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                        encoding="utf-8")

    out = tmp_path / "out"
    result = ab.resummarize(str(raw_path), out_dir=str(out), seed=0)
    assert result["records"] == 4
    assert result["paired_units"] == 2
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "当前解析器" in summary
    assert (out / "blind-review.csv").exists()
    assert (out / "blind-key.csv").exists()

    # 重算用的是 raw 里的原文(旧 parsed 不参与), 且不改写源文件
    first = json.loads(raw_path.read_text(encoding="utf-8").splitlines()[0])
    assert first["parsed"]["description"] == "旧解析"
    reparsed = ab.captionmod._parse(raw)
    assert reparsed.valence == 0.0
