"""CLI 层: delete 的目录批量删除、dry-run 与确认。"""
import io
import os
import subprocess
import sys

from semantic_vault.cli import main
from semantic_vault.config import Config
from semantic_vault.db import Database, db_path
from semantic_vault.models import MediaUnit, UnitFeatures, UnitResult, UnitTags, AssetInfo


def _scene(i, s, e):
    return UnitResult(
        unit=MediaUnit(index=i, start_time=s, end_time=e),
        tags=UnitTags(shot_type="static", content="b_roll", audio="music", pace="normal"),
        features=UnitFeatures(brightness=100.0),
    )


def _make_db(out_dir, paths):
    db = Database(str(out_dir / "semantic_vault.db"))
    ids = []
    for path in paths:
        vid = db.upsert_asset(AssetInfo(path=path, name=os.path.basename(path)))
        db.replace_units(vid, [_scene(0, 0.0, 2.0), _scene(1, 2.0, 4.0)])
        ids.append(vid)
    db.close()
    return ids


def _cfg(out_dir):
    cfg = Config()
    cfg.output.dir = str(out_dir)
    return cfg


def test_python_m_entry_is_wired():
    # cli.py 少了 `if __name__ == "__main__"` 时 `python -m semantic_vault.cli` 会静默退出 0,
    # 用户以为命令跑了, 实际什么都没发生(旧库也就不会被迁移)。
    proc = subprocess.run(
        [sys.executable, "-m", "semantic_vault.cli", "--version"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "semantic-vault" in proc.stdout


def test_videos_under_matches_only_real_subtree(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    base = tmp_path / "base"
    ids = _make_db(
        out,
        [str(base / "a.mp4"), str(base / "sub" / "b.mp4"), str(tmp_path / "baseX" / "c.mp4")],
    )
    db = Database(str(db_path(_cfg(out))))
    assert {v["id"] for v in db.assets_under(str(base))} == {ids[0], ids[1]}
    assert {v["id"] for v in db.assets_under(str(base / "a.mp4"))} == {ids[0]}
    db.close()


def test_delete_directory_dry_run_then_yes(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    base = tmp_path / "base"
    _make_db(
        out,
        [str(base / "a.mp4"), str(base / "sub" / "b.mp4"), str(tmp_path / "other" / "c.mp4")],
    )

    assert main(["delete", str(base), "-o", str(out), "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "将删除 2 个已入库资产的记录" in printed
    assert "--dry-run" in printed
    db = Database(str(out / "semantic_vault.db"))
    assert len(db.list_assets()) == 3          # dry-run 不删
    db.close()

    assert main(["delete", str(base), "-o", str(out), "--yes"]) == 0
    db = Database(str(out / "semantic_vault.db"))
    left = db.list_assets()
    assert [v["name"] for v in left] == ["c.mp4"]
    db.close()


def test_units_kind_mismatch_is_reported(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    db = Database(str(out / "semantic_vault.db"))
    vid = db.upsert_asset(AssetInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_units(vid, [_scene(0, 0.0, 2.0)])
    db.close()

    assert main(["units", str(vid), "--kind", "audio", "-o", str(out)]) == 0
    captured = capsys.readouterr()
    assert "不是 audio" in captured.err          # --kind 不再被静默忽略
    assert "共 0 个单元" in captured.out

    assert main(["units", str(vid), "--kind", "video", "-o", str(out)]) == 0
    assert "共 1 个单元" in capsys.readouterr().out


def test_delete_without_yes_in_non_tty(tmp_path, capsys, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    _make_db(out, [str(tmp_path / "v" / "a.mp4")])
    monkeypatch.setattr("sys.stdin", io.StringIO())   # isatty() 为 False
    assert main(["delete", "1", "-o", str(out)]) == 1
    assert "非交互环境" in capsys.readouterr().err
    db = Database(str(out / "semantic_vault.db"))
    assert len(db.list_assets()) == 1
    db.close()


def test_delete_unknown_ref_reports(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    _make_db(out, [str(tmp_path / "v" / "a.mp4")])
    assert main(["delete", "不存在的片子", "-o", str(out), "--yes"]) == 1
    assert "未找到匹配的资产" in capsys.readouterr().err


def test_delete_by_id_still_works(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    _make_db(out, [str(tmp_path / "v" / "a.mp4"), str(tmp_path / "v" / "b.mp4")])
    assert main(["delete", "2", "-o", str(out), "--yes"]) == 0
    db = Database(str(out / "semantic_vault.db"))
    assert [v["name"] for v in db.list_assets()] == ["a.mp4"]
    db.close()


def test_analyze_keeps_going_after_one_file_fails(tmp_path, monkeypatch):
    """批量入库时单个文件出错不能中断整批(否则剩下几小时的文件全不处理)。"""
    from semantic_vault import pipeline

    calls = []

    def fake_asset(path, cfg, *args, **kwargs):
        calls.append(path)
        if len(calls) == 1:
            raise ValueError("bad file")
        return 1

    monkeypatch.setattr(pipeline, "process_asset", fake_asset)
    out = tmp_path / "out"
    out.mkdir()
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.jpg"
    for p in (a, b):
        p.write_bytes(b"x")

    rc = main(["analyze", str(a), str(b), "--no-caption", "-o", str(out)])
    assert rc == 1                  # 有失败, 返回非 0
    assert len(calls) == 2          # 第二个文件仍被处理
