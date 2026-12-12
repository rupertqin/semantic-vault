"""图片管线: 单单元、无时间轴、VLM 描述与 OCR 文本分开存。"""
import cv2
import numpy as np

from semantic_vault import caption, ocr
from semantic_vault.config import Config
from semantic_vault.db import Database, db_path
from semantic_vault.pipeline import process_image


def _png(path, w=320, h=200):
    img = np.full((h, w, 3), (30, 40, 60), dtype=np.uint8)
    cv2.putText(img, "POSTER", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (240, 240, 240), 3)
    assert cv2.imwrite(str(path), img)


def _cfg(tmp_path, ocr_on=True):
    cfg = Config()
    cfg.output.dir = str(tmp_path / "out")
    cfg.caption.enabled = True
    cfg.image.ocr = ocr_on
    return cfg


def test_image_creates_single_unit_without_timeline(tmp_path, monkeypatch):
    path = tmp_path / "poster.png"
    _png(path)
    before = path.read_bytes()

    monkeypatch.setattr(caption, "load_model", lambda cfg: {"fake": True})
    monkeypatch.setattr(
        caption, "describe_image",
        lambda p, pack, cfg: caption.CaptionResult(
            description="深色背景的电影海报", mood=["神秘"], shot_scale="全景", content="文字",
        ),
    )
    monkeypatch.setattr(ocr, "ocr_text", lambda paths, langs=None: ["夜上海 2026"])

    cfg = _cfg(tmp_path)
    asset_id = process_image(str(path), cfg)

    db = Database(db_path(cfg))
    asset = db.get_asset(asset_id)
    assert asset["kind"] == "image"
    assert (asset["width"], asset["height"]) == (320, 200)
    assert asset["duration"] is None

    units = db.list_units(asset_id)
    assert len(units) == 1
    unit = units[0]
    assert unit["start_time"] is None and unit["end_time"] is None
    assert unit["duration"] is None
    assert unit["description"] == "深色背景的电影海报"
    assert unit["description_source"] == "vlm"
    assert unit["ocr_text"] == "夜上海 2026"
    for tag in ("神秘", "全景", "文字"):
        assert tag in unit["tags"], tag

    # OCR 文本进全文检索
    assert [r["id"] for r in db.search_units("夜上海")] == [unit["id"]]
    # 描述与 OCR 是两列
    assert "夜上海" not in (unit["description"] or "")
    # 源文件一个字节都没变
    assert path.read_bytes() == before
    db.close()


def test_image_without_ocr(tmp_path, monkeypatch):
    path = tmp_path / "p.png"
    _png(path)
    monkeypatch.setattr(caption, "load_model", lambda cfg: {"fake": True})
    monkeypatch.setattr(
        caption, "describe_image",
        lambda p, pack, cfg: caption.CaptionResult(description="一张海报", mood=[]),
    )

    cfg = _cfg(tmp_path, ocr_on=False)
    asset_id = process_image(str(path), cfg)
    db = Database(db_path(cfg))
    unit = db.list_units(asset_id)[0]
    assert unit["ocr_text"] is None
    db.close()


def test_image_without_model_still_analyzed(tmp_path, monkeypatch):
    path = tmp_path / "p.png"
    _png(path)
    monkeypatch.setattr(caption, "load_model", lambda cfg: None)

    cfg = _cfg(tmp_path, ocr_on=False)
    asset_id = process_image(str(path), cfg)
    db = Database(db_path(cfg))
    unit = db.list_units(asset_id)[0]
    assert unit["description"] is None
    assert unit["tags"]          # CV 标签仍在
    db.close()
