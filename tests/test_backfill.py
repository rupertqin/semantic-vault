"""回填画面判定: 资产分组、音频跳过、零 OCR 重判、图片/视频分支与连续失败停手。"""
import json

import numpy as np

from semantic_video import backfill, screen, textfacts
from semantic_video.config import Config, ScreenConfig
from semantic_video.db import Database
from semantic_video.models import (
    AssetInfo, KIND_AUDIO, KIND_IMAGE, KIND_VIDEO, MediaUnit, UnitFeatures, UnitResult,
    UnitTags, tag_hits,
)


def _unit(i, s, e, **kwargs):
    return UnitResult(
        unit=MediaUnit(index=i, start_time=s, end_time=e),
        tags=UnitTags(), features=UnitFeatures(), hits=tag_hits([]), **kwargs,
    )


def _asset(db, path, kind, units):
    aid = db.upsert_asset(AssetInfo(path=path, name=path.rsplit("/", 1)[-1], kind=kind))
    db.replace_units(aid, units)
    return aid


def _cfg(db_path):
    cfg = Config()
    cfg.database.path = str(db_path)
    return cfg


def _frames_text(**kwargs):
    """一帧一行字(默认顶部正文, 给 y 就换成贴底字幕)。"""
    line = {"text": "标题", "x": 0.2, "y": 0.2, "w": 0.4, "h": 0.06}
    line.update(kwargs)
    return json.dumps({"v": 1, "frames": [{"t": 0.0, "lines": [line]}]}, ensure_ascii=False)


def _facts(lines=5, **line_kwargs):
    return textfacts.TextFacts(text_lines=lines, ocr_frames=_frames_text(**line_kwargs))


class _FakeCap:
    def isOpened(self):
        return True

    def get(self, prop):
        return 30.0

    def release(self):
        return None


def test_group_by_asset_keeps_order():
    rows = [
        {"asset_id": 2, "idx": 0}, {"asset_id": 1, "idx": 1},
        {"asset_id": 1, "idx": 0}, {"asset_id": 2, "idx": 1},
    ]
    groups = backfill._group_by_asset(rows)
    assert list(groups) == [2, 1]
    assert [r["idx"] for r in groups[1]] == [1, 0]


def test_split_tasks_breaks_large_asset_into_chunks():
    """大资产拆块: 长尾不再由最大的那部片决定"""
    rows = [{"asset_id": 1, "idx": i} for i in range(10)]
    blocks = backfill._split_tasks(rows, 4)
    assert [len(block) for block in blocks] == [4, 4, 2]
    assert [r["idx"] for block in blocks for r in block] == list(range(10))


def test_split_tasks_never_mixes_assets():
    rows = [{"asset_id": 1, "idx": 0}, {"asset_id": 2, "idx": 0}, {"asset_id": 1, "idx": 1}]
    blocks = backfill._split_tasks(rows, 100)
    assert [[r["asset_id"] for r in block] for block in blocks] == [[1, 1], [2]]


def test_split_tasks_chunk_zero_still_progresses():
    rows = [{"asset_id": 1, "idx": i} for i in range(3)]
    assert [len(block) for block in backfill._split_tasks(rows, 0)] == [1, 1, 1]


def test_run_uses_configured_chunk(tmp_path, monkeypatch):
    db_path = tmp_path / "chunk.db"
    with Database(str(db_path)) as db:
        _asset(db, "/v/a.mp4", KIND_VIDEO,
               [_unit(i, float(i), float(i + 1)) for i in range(5)])

    calls = []

    def fake_asset(db_path, path, kind, rows, cfg):
        calls.append([r["idx"] for r in rows])
        return backfill.BackfillStats(units=len(rows), done=len(rows))

    monkeypatch.setattr(backfill, "_backfill_asset", fake_asset)
    cfg = _cfg(db_path)
    cfg.screen.backfill_chunk = 2
    stats = backfill.run(cfg, jobs=1)
    assert calls == [[0, 1], [2, 3], [4]]
    assert stats.done == 5


def test_run_jobs_zero_falls_back_to_config(tmp_path, monkeypatch):
    """-j 不给(jobs=0)时并发取 screen.backfill_jobs, 不再写死 1"""
    db_path = tmp_path / "jobs.db"
    with Database(str(db_path)) as db:
        _asset(db, "/v/a.mp4", KIND_VIDEO, [_unit(0, 0.0, 1.0)])

    monkeypatch.setattr(
        backfill, "_backfill_asset",
        lambda db_path, path, kind, rows, cfg: backfill.BackfillStats(
            units=len(rows), done=len(rows)
        ),
    )
    cfg = _cfg(db_path)
    cfg.screen.backfill_jobs = 1          # 单个工作进程, 测试里别真开子进程
    assert backfill.run(cfg, jobs=0).done == 1
    assert ScreenConfig().backfill_jobs == 2      # 默认值: Vision 单进程吃 4~5 核, 按核数配会超卖
    assert ScreenConfig().backfill_chunk == 400


def test_run_skips_audio_units(tmp_path, monkeypatch):
    db_path = tmp_path / "f.db"
    with Database(str(db_path)) as db:
        _asset(db, "/v/a.mp4", KIND_VIDEO, [_unit(0, 0.0, 2.0), _unit(1, 2.0, 4.0)])
        _asset(db, "/v/b.m4a", KIND_AUDIO, [_unit(0, 0.0, 30.0)])

    calls = []

    def fake_asset(db_path, path, kind, rows, cfg):
        calls.append((path, kind, [r["idx"] for r in rows]))
        return backfill.BackfillStats(units=len(rows), done=len(rows))

    monkeypatch.setattr(backfill, "_backfill_asset", fake_asset)
    stats = backfill.run(_cfg(db_path), jobs=1)
    assert calls == [("/v/a.mp4", KIND_VIDEO, [0, 1])]
    assert stats.done == 2


def test_image_asset_writes_facts_and_verdict(tmp_path, monkeypatch):
    db_path = tmp_path / "img.db"
    with Database(str(db_path)) as db:
        _asset(db, "/v/p.png", KIND_IMAGE, [_unit(0, None, None)])

    monkeypatch.setattr(backfill.media, "read_image", lambda p: np.zeros((8, 8, 3), np.uint8))
    # 贴底字幕: 行顶 0.88 → 要裁 0.12
    monkeypatch.setattr(
        backfill.textfacts, "analyze_frames", lambda frames, cfg: _facts(7, y=0.88)
    )

    with Database(str(db_path)) as db:
        rows = db.units_missing_screen(version=1)
        stats = backfill._backfill_asset(str(db_path), "/v/p.png", KIND_IMAGE, rows, _cfg(db_path))
    assert stats.done == 1 and not stats.failed
    with Database(str(db_path)) as db:
        row = db.conn.execute(
            "SELECT text_lines, subtitle_band, ocr_frames, is_ad, text_card, text_level, "
            "has_subtitle, screen_version FROM units"
        ).fetchone()
    assert row["text_lines"] == 7
    assert row["subtitle_band"] == 0.12
    assert row["ocr_frames"]
    assert row["is_ad"] == 0 and row["text_card"] == 0
    assert row["text_level"] == "sparse"      # 只有一行
    assert row["has_subtitle"] == 1
    assert row["screen_version"] == ScreenConfig().version


def test_video_asset_updates_and_stops_after_consecutive_failures(tmp_path, monkeypatch):
    db_path = tmp_path / "vid.db"
    with Database(str(db_path)) as db:
        _asset(db, "/v/a.mp4", KIND_VIDEO, [_unit(i, float(i), float(i + 1)) for i in range(10)])

    monkeypatch.setattr(backfill.cv2, "VideoCapture", lambda path: _FakeCap())
    monkeypatch.setattr(
        backfill.features, "sample_scene_frames",
        lambda cap, scene, fps, scfg: [(scene.start_time, np.zeros((8, 8, 3), np.uint8))],
    )
    # 先成功 2 条, 之后一直失败: 连败 5 条后停手, 剩下的算 skipped
    results = iter([_facts(), _facts()] + [textfacts.TextFacts()] * 20)
    monkeypatch.setattr(backfill.textfacts, "analyze_frames", lambda frames, cfg: next(results))

    with Database(str(db_path)) as db:
        rows = db.units_missing_screen(version=1)
        stats = backfill._backfill_asset(str(db_path), "/v/a.mp4", KIND_VIDEO, rows, _cfg(db_path))

    assert stats.done == 2
    assert stats.failed == backfill.MAX_CONSECUTIVE_FAILURES
    assert stats.skipped == 10 - 2 - backfill.MAX_CONSECUTIVE_FAILURES
    with Database(str(db_path)) as db:
        done, total = db.screen_coverage(1)
    assert (done, total) == (2, 10)


def test_existing_frames_are_rejudged_without_reading_video(tmp_path, monkeypatch):
    """有行框的单元只重判: 版本升级/换词表不该再抽帧。"""
    db_path = tmp_path / "rejudge.db"
    with Database(str(db_path)) as db:
        _asset(db, "/v/a.mp4", KIND_VIDEO, [
            _unit(0, 0.0, 2.0, text_lines=1, ocr_frames=_frames_text(y=0.88)),
        ])

    def boom(*args, **kwargs):
        raise AssertionError("不该打开视频/调 OCR")

    monkeypatch.setattr(backfill.cv2, "VideoCapture", boom)
    monkeypatch.setattr(backfill.textfacts, "analyze_frames", boom)

    with Database(str(db_path)) as db:
        rows = db.units_missing_screen(version=ScreenConfig().version)
        stats = backfill._backfill_asset(str(db_path), "/v/a.mp4", KIND_VIDEO, rows, _cfg(db_path))

    assert stats.done == 1 and stats.rejudged == 1
    with Database(str(db_path)) as db:
        row = db.conn.execute(
            "SELECT text_lines, subtitle_band, has_subtitle, screen_version, text_level "
            "FROM units"
        ).fetchone()
        done, total = db.screen_coverage(ScreenConfig().version)
    assert row["text_lines"] == 1             # 事实不动
    assert row["subtitle_band"] == 0.12
    assert row["has_subtitle"] == 1
    assert row["text_level"] == "sparse"
    assert row["screen_version"] == ScreenConfig().version
    assert (done, total) == (1, 1)


def test_stale_version_is_rejudged(tmp_path, monkeypatch):
    """screen_version < 当前版本也属于要重判的缺口。"""
    db_path = tmp_path / "stale.db"
    with Database(str(db_path)) as db:
        _asset(db, "/v/a.mp4", KIND_VIDEO, [
            _unit(0, 0.0, 2.0, text_lines=1, ocr_frames=_frames_text(), screen_version=1),
        ])
    with Database(str(db_path)) as db:
        assert db.units_missing_screen(version=1) == []
        assert len(db.units_missing_screen(version=2)) == 1


def test_video_asset_unreadable_file(tmp_path):
    db_path = tmp_path / "bad.db"
    with Database(str(db_path)) as db:
        _asset(db, "/nope/missing.mp4", KIND_VIDEO, [_unit(0, 0.0, 2.0)])
    with Database(str(db_path)) as db:
        rows = db.units_missing_screen(version=1)
        stats = backfill._backfill_asset(
            str(db_path), "/nope/missing.mp4", KIND_VIDEO, rows, _cfg(db_path)
        )
    assert stats.failed == 1 and stats.done == 0


def test_screen_judge_is_reused_not_reimplemented():
    """回填必须用 screen.judge, 别在 backfill 里再写一套阈值。"""
    assert backfill.screen is screen
