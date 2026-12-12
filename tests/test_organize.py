"""按用途整理文件: 计划/碰撞/移动+库同步/回滚/坏文件隔离。"""
import json
import os

import pytest

from semantic_vault import organize
from semantic_vault.config import Config
from semantic_vault.db import Database
from semantic_vault.models import (
    KIND_AUDIO, AssetInfo, MediaUnit, UnitFeatures, UnitResult, UnitTags,
)


def _add_audio(db, path, role="music", score=0.5, margin=0.2):
    info = AssetInfo(
        path=str(path), name=os.path.basename(str(path)), kind=KIND_AUDIO,
        duration=10.0, sample_rate=44100, channels=2,
    )
    aid = db.upsert_asset(info)
    res = UnitResult(
        unit=MediaUnit(index=0, start_time=0.0, end_time=10.0),
        tags=UnitTags(), features=UnitFeatures(loudness_db=-20.0, fade_in=0.1, fade_out=0.1),
    )
    uid = db.replace_units(aid, [res])[0]
    db.set_unit_role(
        uid, role, score=score, margin=margin, second="sfx",
        scores={"music": score}, source="clap",
    )
    return aid, uid


def _root(tmp_path):
    root = tmp_path / "Audio"
    (root / "pixabay").mkdir(parents=True)
    return root


def test_plan_maps_role_to_folder(tmp_path):
    root = _root(tmp_path)
    src = root / "pixabay" / "a.mp3"
    src.write_bytes(b"x" * 16)
    db = Database(str(tmp_path / "t.db"))
    _add_audio(db, src, "music")
    plan = organize.plan(db, Config(), root=str(root), fix_broken=False)
    assert len(plan.entries) == 1
    entry = plan.entries[0]
    assert entry.new_path == str(root / "music" / "a.mp3")
    assert entry.status == "planned"


def test_plan_sends_unreliable_to_review(tmp_path):
    root = _root(tmp_path)
    src = root / "pixabay" / "b.mp3"
    src.write_bytes(b"x" * 16)
    db = Database(str(tmp_path / "t.db"))
    _add_audio(db, src, "music", score=0.10, margin=0.01)   # 低于闸门
    plan = organize.plan(db, Config(), root=str(root), fix_broken=False)
    assert os.path.basename(os.path.dirname(plan.entries[0].new_path)) == "review"


def test_plan_skips_when_already_in_place(tmp_path):
    root = _root(tmp_path)
    (root / "music").mkdir()
    src = root / "music" / "c.mp3"
    src.write_bytes(b"x" * 16)
    db = Database(str(tmp_path / "t.db"))
    _add_audio(db, src, "music")
    plan = organize.plan(db, Config(), root=str(root), fix_broken=False)
    assert plan.entries[0].status == "skipped"


def test_plan_renames_on_collision(tmp_path):
    root = _root(tmp_path)
    (root / "music").mkdir()
    (root / "music" / "d.mp3").write_bytes(b"old")
    src = root / "pixabay" / "d.mp3"
    src.write_bytes(b"x" * 16)
    db = Database(str(tmp_path / "t.db"))
    _add_audio(db, src, "music")
    plan = organize.plan(db, Config(), root=str(root), fix_broken=False)
    assert plan.entries[0].new_path.endswith("d__2.mp3")


def test_apply_moves_file_and_updates_db(tmp_path):
    root = _root(tmp_path)
    src = root / "pixabay" / "e.mp3"
    src.write_bytes(b"x" * 16)
    db = Database(str(tmp_path / "t.db"))
    aid, _ = _add_audio(db, src, "music")
    plan = organize.plan(db, Config(), root=str(root), fix_broken=False)
    manifest = str(tmp_path / "manifest.json")
    organize.apply(plan, db, manifest)

    assert not src.exists()
    moved = root / "music" / "e.mp3"
    assert moved.exists()
    assert db.get_asset(aid)["path"] == str(moved)
    assert db.get_asset(aid)["name"] == "e.mp3"
    data = json.loads(open(manifest, encoding="utf-8").read())
    assert data["schema"] == organize.MANIFEST_SCHEMA
    assert data["entries"][0]["status"] == "moved"


def test_rollback_restores_file_and_path(tmp_path):
    root = _root(tmp_path)
    src = root / "pixabay" / "f.mp3"
    src.write_bytes(b"x" * 16)
    db = Database(str(tmp_path / "t.db"))
    aid, _ = _add_audio(db, src, "music")
    plan = organize.plan(db, Config(), root=str(root), fix_broken=False)
    manifest = str(tmp_path / "manifest.json")
    organize.apply(plan, db, manifest)

    ok, bad = organize.rollback(manifest, db)
    assert (ok, bad) == (1, 0)
    assert src.exists()
    assert not (root / "music" / "f.mp3").exists()
    assert db.get_asset(aid)["path"] == str(src)


def test_broken_file_goes_to_broken_dir(tmp_path, monkeypatch):
    root = _root(tmp_path)
    bad = root / "pixabay" / "bad.m4a"
    bad.write_bytes(b"not a container")
    monkeypatch.setattr(organize, "_probe_ok", lambda _p: False)
    db = Database(str(tmp_path / "t.db"))
    plan = organize.plan(db, Config(), root=str(root), fix_broken=True)
    entries = [e for e in plan.entries if e.role == "broken"]
    assert len(entries) == 1
    assert os.path.basename(os.path.dirname(entries[0].new_path)) == organize.BROKEN_DIR


def test_probe_ok_skips_known_good_file(tmp_path, monkeypatch):
    root = _root(tmp_path)
    good = root / "pixabay" / "g.m4a"
    good.write_bytes(b"x")
    monkeypatch.setattr(organize, "_probe_ok", lambda _p: True)
    db = Database(str(tmp_path / "t.db"))
    plan = organize.plan(db, Config(), root=str(root), fix_broken=True)
    assert not [e for e in plan.entries if e.role == "broken"]


def test_same_name_in_different_subdirs_gets_unique_targets(tmp_path):
    # 同一批里两个同名文件会规划到同一目标目录: 不加预留集合会互相覆盖
    root = _root(tmp_path)
    (root / "bgm").mkdir()
    a = root / "pixabay" / "same.mp3"
    b = root / "bgm" / "same.mp3"
    a.write_bytes(b"a" * 8)
    b.write_bytes(b"b" * 8)
    db = Database(str(tmp_path / "t.db"))
    _add_audio(db, a, "music")
    _add_audio(db, b, "music")
    plan = organize.plan(db, Config(), root=str(root), fix_broken=False)
    targets = [e.new_path for e in plan.entries if e.status == "planned"]
    assert len(targets) == 2
    assert len(set(targets)) == 2          # 目标必须唯一
    assert any(t.endswith("same__2.mp3") for t in targets)


def test_user_role_is_not_sent_to_review(tmp_path):
    root = _root(tmp_path)
    src = root / "pixabay" / "h.mp3"
    src.write_bytes(b"x" * 16)
    db = Database(str(tmp_path / "t.db"))
    _, uid = _add_audio(db, src, "music", score=0.05, margin=0.0)
    db.set_unit_role(uid, "music", source="user", overwrite_user=True)
    assert not organize.needs_review(db.audio_units()[0], Config())
    plan = organize.plan(db, Config(), root=str(root), fix_broken=False)
    assert os.path.basename(os.path.dirname(plan.entries[0].new_path)) == "music"


def test_machine_rerun_does_not_overwrite_user_role(tmp_path):
    db = Database(str(tmp_path / "t.db"))
    path = tmp_path / "i.mp3"
    path.write_bytes(b"x")
    _, uid = _add_audio(db, path, "music")
    db.set_unit_role(uid, "sfx", source="user", overwrite_user=True)
    db.set_unit_role(uid, "music", source="clap")      # 默认不覆盖人工
    assert db.audio_units()[0]["audio_role"] == "sfx"
    db.set_unit_role(uid, "music", source="clap", overwrite_user=True)
    assert db.audio_units()[0]["audio_role"] == "music"


def test_infer_root_rejects_too_shallow():
    assert organize.infer_root(["/a.mp3", "/b.mp3"]) is None


def test_move_file_restores_when_size_mismatch(tmp_path, monkeypatch):
    # 移动后校验失败必须把文件搬回原位, 否则库内旧路径悬空、回滚也找不到
    src = tmp_path / "j.mp3"
    src.write_bytes(b"x" * 8)
    dst = tmp_path / "out" / "j.mp3"
    entry = organize.MoveEntry(
        asset_id=1, old_path=str(src), new_path=str(dst), role="music",
    )
    calls = {"n": 0}
    real = os.path.getsize

    def fake(path):
        calls["n"] += 1
        return real(path) if calls["n"] == 1 else real(path) + 1

    monkeypatch.setattr(organize.os.path, "getsize", fake)
    with pytest.raises(OSError):
        organize._move_file(entry)
    assert src.exists()
    assert not dst.exists()


def test_move_file_rejects_missing_source(tmp_path):
    entry = organize.MoveEntry(
        asset_id=1, old_path=str(tmp_path / "nope.mp3"),
        new_path=str(tmp_path / "out" / "nope.mp3"), role="music",
    )
    try:
        organize._move_file(entry)
    except OSError as exc:
        assert "源文件不存在" in str(exc)
    else:                                   # pragma: no cover
        raise AssertionError("应当抛 OSError")
