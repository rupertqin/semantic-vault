"""素材清单: 可用区间与可循环判定(纯推导, 不依赖模型)。"""
from semantic_vault import catalog


def test_usable_range_trims_fade():
    assert catalog.usable_range(15.0, 0.064, 0.088) == [0.064, 14.912]


def test_usable_range_without_fade_is_whole_clip():
    assert catalog.usable_range(10.0, None, None) == [0.0, 10.0]


def test_usable_range_falls_back_when_fade_eats_everything():
    # 淡入 0.5s + 淡出 3s 几乎吃掉 2.3s 素材 -> 退回整段, 不给负区间
    assert catalog.usable_range(2.3, 0.5, 3.0) == [0.0, 2.3]


def test_usable_range_zero_duration():
    assert catalog.usable_range(None, None, None) == [0.0, 0.0]


def test_loopable_accepts_clean_loop():
    assert catalog.is_loopable(15.0, 0.0, 0.06, 0.09) is True


def test_loopable_rejects_short_or_faded():
    assert catalog.is_loopable(2.3, 0.0, 0.1, 0.1) is False          # 太短
    assert catalog.is_loopable(30.0, 0.45, 0.1, 0.1) is False        # 静音太多
    assert catalog.is_loopable(30.0, 0.0, 0.1, 1.3) is False         # 尾音淡出长


def test_write_json_has_schema(tmp_path):
    rows = [{
        "asset_id": 1, "unit_id": 2, "path": "/a/b.wav", "file": "b.wav",
        "role": "music", "duration": 10.0, "usable": [0.0, 10.0],
        "tags": [{"name": "温馨", "source": "clap", "score": 0.5}],
    }]
    out = tmp_path / "catalog.json"
    catalog.write(rows, str(out), "json", root="/a")
    import json
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == catalog.CATALOG_SCHEMA
    assert data["count"] == 1
    assert data["root"] == "/a"


def test_write_csv_flattens_tags(tmp_path):
    rows = [{
        "asset_id": 1, "unit_id": 2, "path": "/a/b.wav", "file": "b.wav",
        "role": "music", "usable": [0.0, 10.0],
        "tags": [{"name": "温馨", "source": "clap", "score": 0.5},
                 {"name": "钢琴", "source": "clap", "score": 0.4}],
    }]
    out = tmp_path / "catalog.csv"
    catalog.write(rows, str(out), "csv")
    text = out.read_text(encoding="utf-8")
    assert "温馨、钢琴" in text
    assert "0-10" in text
