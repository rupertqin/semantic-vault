"""缩略图回填与静态素材页测试。"""
import json
import os
import re

import cv2
import numpy as np

from semantic_vault import gallery
from semantic_vault.config import Config
from semantic_vault.db import Database
from semantic_vault.models import (
    AssetInfo, MediaUnit, UnitFeatures, UnitResult, UnitTags, tag_hits,
)


def _make_video(path, seconds=6, fps=12, size=(320, 180)):
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
    )
    total = seconds * fps
    for i in range(total):
        frame = np.full((size[1], size[0], 3), (i * 255 // max(1, total)), dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _result(i, s, e, tags=None, desc=""):
    return UnitResult(
        unit=MediaUnit(index=i, start_time=s, end_time=e),
        tags=UnitTags(shot_type="static", content="b_roll", audio="music", pace="normal"),
        features=UnitFeatures(brightness=100.0),
        hits=tag_hits(tags or []),
        description=desc,
    )


def _setup(tmp_path):
    cfg = Config()
    cfg.output.dir = str(tmp_path / "out")
    os.makedirs(cfg.output.dir, exist_ok=True)
    db = Database(str(tmp_path / "out" / "db.sqlite"))
    video = tmp_path / "v.mp4"
    _make_video(video)
    vid = db.upsert_asset(AssetInfo(path=str(video), name="v.mp4", duration=6.0, fps=12))
    db.replace_units(
        vid,
        [
            _result(0, 0, 3, ["人物"], "夜晚森林里独自散步"),
            _result(1, 3, 6, ["风景"], "清晨的山谷"),
        ],
    )
    return cfg, db, vid


def test_generate_thumbnails_fills_column(tmp_path):
    cfg, db, vid = _setup(tmp_path)
    made = gallery.generate_thumbnails(db, cfg)
    assert made == 2
    rows = db.list_units(vid)
    for row in rows:
        assert row["thumbnail_path"]
        assert os.path.exists(row["thumbnail_path"])
        img = cv2.imread(row["thumbnail_path"])
        assert img is not None and img.shape[1] == gallery.THUMB_WIDTH
    # 再跑一次不重复生成
    assert gallery.generate_thumbnails(db, cfg) == 0
    db.close()


def test_build_gallery_embeds_data(tmp_path):
    cfg, db, vid = _setup(tmp_path)
    gallery.generate_thumbnails(db, cfg)
    out = gallery.build_gallery(db, cfg)
    assert os.path.exists(out)
    html = open(out, encoding="utf-8").read()

    payload = json.loads(re.search(r"const DATA = (\[.*?\]);", html, re.S).group(1))
    assert len(payload) == 2
    assert payload[0]["asset_name"] == "v.mp4"
    assert "夜晚森林" in payload[0]["description"]
    assert payload[0]["thumb"].startswith("thumbs/")
    assert payload[0]["play"].startswith("file://")
    assert "--bg" in html and "const DATA" in html
    assert "{{" not in html  # 模板占位符都渲染掉了
    db.close()


def test_gallery_marks_ad_scenes(tmp_path):
    from semantic_vault import events
    from semantic_vault.ads import AdCandidate

    cfg, db, vid = _setup(tmp_path)
    events.save_candidates(
        db, vid, [AdCandidate(start=3.0, end=6.0, confidence=0.9, subtype="gambling", score=3.0)]
    )
    out = gallery.build_gallery(db, cfg)
    html = open(out, encoding="utf-8").read()
    payload = json.loads(re.search(r"const DATA = (\[.*?\]);", html, re.S).group(1))
    assert [p["is_ad"] for p in payload] == [False, True]
    db.close()


def test_build_gallery_custom_out(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    out = gallery.build_gallery(db, cfg, out_path=str(tmp_path / "web" / "index.html"))
    assert os.path.exists(out)
    db.close()
