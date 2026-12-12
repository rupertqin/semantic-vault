import json

from semantic_vault.output import export_rows


def _rows():
    return [
        {"idx": 0, "start": 0.0, "end": 2.0, "tags": ["人物", "有字幕"]},
        {"idx": 1, "start": 2.0, "end": 4.0, "tags": ["风景", "无字幕"]},
    ]


def test_export_csv(tmp_path):
    p = tmp_path / "s.csv"
    export_rows(_rows(), str(p), "csv")
    text = p.read_text(encoding="utf-8")
    assert "idx" in text
    assert "人物,有字幕" in text


def test_export_json(tmp_path):
    p = tmp_path / "s.json"
    export_rows(_rows(), str(p), "json")
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data[0]["tags"] == ["人物", "有字幕"]


def test_export_csv_empty(tmp_path):
    p = tmp_path / "e.csv"
    export_rows([], str(p), "csv")
    assert p.read_text(encoding="utf-8") == ""
