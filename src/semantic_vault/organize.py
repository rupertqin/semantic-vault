"""按用途整理音频源文件: 同盘移动 + 库内路径同步 + manifest 回滚。

这是 ``README`` 里「源文件保持原位」约定的**唯一例外**, 由用户显式发起
(``organize --apply``)。三条硬约束:

1. **同盘才动**: 跨盘 ``shutil.move`` 是"复制+删除", 慢且中途失败会丢文件;
   ``st_dev`` 不同直接拒绝该条。
2. **先写 manifest 再动文件**: 每次状态变化都全量重写 manifest 并 fsync,
   崩溃后 ``organize --rollback <manifest>`` 可以逐条还原。
3. **逐条事务**: 移动 -> 校验目标大小 -> 更新 ``assets.path``;
   库更新失败就把文件移回并标记 ``failed``。

绝不删除任何文件: 识别为损坏的音频只移到 ``_损坏`` 目录并在报告里列出。
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from . import media
from . import role as rolemod
from .config import Config
from .db import Database
from .models import KIND_AUDIO

log = logging.getLogger(__name__)

MANIFEST_SCHEMA = "semantic-vault/reorg@1"
BROKEN_DIR = "_broken"
SIDECAR_SUFFIXES = (".ghd",)      # 下载器的分段残留, 跟着主文件一起搬


@dataclass
class MoveEntry:
    asset_id: int
    old_path: str
    new_path: str
    role: str
    size: int = 0
    status: str = "planned"       # planned | moved | skipped | failed | restored
    reason: str = ""


@dataclass
class MovePlan:
    root: str
    entries: list[MoveEntry] = field(default_factory=list)
    manifest: str = ""

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.entries:
            out[e.status] = out.get(e.status, 0) + 1
        return out


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def infer_root(paths: list[str]) -> Optional[str]:
    """所有音频路径的最深公共目录; 过浅(根/home)时返回 None 要求显式 --root。"""
    dirs = [os.path.dirname(os.path.abspath(p)) for p in paths if p]
    if not dirs:
        return None
    root = os.path.commonpath(dirs)
    if root in (os.sep, os.path.expanduser("~")) or root.count(os.sep) < 2:
        return None
    return root


def needs_review(unit: dict[str, Any], cfg: Config) -> bool:
    """是否需要人工核对; 人工指定(``role_source='user'``)一律信任。

    闸门判定复用 ``role.is_reliable``, 不在两个模块各写一份阈值比较
    (否则改一处配置就会漂移)。
    """
    if (unit.get("role_source") or "") == "user":
        return False
    role_name = unit.get("audio_role") or ""
    if not role_name or role_name == rolemod.UNKNOWN_ROLE:
        return True
    return not rolemod.is_reliable(
        unit.get("role_score"),
        unit.get("role_margin"),
        cfg.audio.role.min_score,
        cfg.audio.role.min_margin,
    )


def _unique_target(directory: str, name: str, reserved: Optional[set[str]] = None) -> str:
    """目标已存在(含本批次已规划的目标)时加 ``__2``/``__3`` 后缀。

    只查磁盘不够: 同一批里两个不同子目录的同名文件会被规划到同一个
    ``new_path``, ``os.replace`` 会静默覆盖前一个, 造成丢文件。
    """
    stem, ext = os.path.splitext(name)
    reserved = reserved if reserved is not None else set()

    def taken(path: str) -> bool:
        return path in reserved or os.path.exists(path)

    candidate = os.path.join(directory, name)
    n = 2
    while taken(candidate):
        candidate = os.path.join(directory, f"{stem}__{n}{ext}")
        n += 1
    reserved.add(candidate)
    return candidate


def _probe_ok(path: str) -> bool:
    """用 ffprobe 判容器是否可读(坏文件在这里被识别出来)。"""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return True      # 没有 ffprobe 就不做判断, 避免误隔离
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    return proc.returncode == 0 and bool((proc.stdout or "").strip())


def plan(
    db: Database, cfg: Config, root: Optional[str] = None, fix_broken: bool = True
) -> MovePlan:
    """生成整理计划(只读, 不动文件)。"""
    units = db.audio_units()
    if root is None:
        root = infer_root([u.get("asset_path") or "" for u in units])
    if not root:
        raise RuntimeError(
            "无法推断公共根目录, 请用 --root 指定(库内音频路径可能分布在多个盘)"
        )
    root = os.path.abspath(root)

    # 一个资产可能对应多个单元(切段时), 以资产为移动单位
    by_asset: dict[int, dict[str, Any]] = {}
    for u in units:
        by_asset.setdefault(int(u["asset_id"]), u)

    entries: list[MoveEntry] = []
    reserved: set[str] = set()
    for asset_id, u in sorted(by_asset.items()):
        old_path = u.get("asset_path") or ""
        if not old_path:
            continue
        if not os.path.abspath(old_path).startswith(root + os.sep):
            entries.append(MoveEntry(
                asset_id, old_path, old_path, u.get("audio_role") or "unknown",
                status="skipped", reason="不在 --root 之下",
            ))
            continue
        role = u.get("audio_role") or rolemod.UNKNOWN_ROLE
        folder = rolemod.dir_for(
            role, needs_review(u, cfg), cfg.audio.role.dirs
        )
        target_dir = os.path.join(root, folder)
        name = os.path.basename(old_path)
        new_path = os.path.join(target_dir, name)
        if os.path.dirname(os.path.abspath(old_path)) == target_dir:
            entries.append(MoveEntry(
                asset_id, old_path, new_path, role, status="skipped", reason="已在目标目录",
            ))
            continue
        new_path = _unique_target(target_dir, name, reserved)
        size = os.path.getsize(old_path) if os.path.exists(old_path) else 0
        entries.append(MoveEntry(asset_id, old_path, new_path, role, size=size))

    if fix_broken:
        entries.extend(_broken_entries(db, root, reserved))

    return MovePlan(root=root, entries=entries)


def _broken_entries(
    db: Database, root: str, reserved: Optional[set[str]] = None
) -> list[MoveEntry]:
    """找出 root 下「在库里查不到且容器不可读」的音频, 计划移到 _损坏。

    递归扫描(素材常在 bgm/effect/pixabay 这类子目录里), 但跳过已经整理好的
    用途目录, 避免二次整理时把目标目录里的文件再判一遍。
    """
    known = {
        os.path.abspath(a["path"])
        for a in db.list_assets()
        if a.get("kind") == KIND_AUDIO
    }
    skip_dirs = set(rolemod.ROLE_DIRS.values()) | {BROKEN_DIR, rolemod.REVIEW_DIR}
    out: list[MoveEntry] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for name in sorted(filenames):
            path = os.path.join(dirpath, name)
            if os.path.splitext(name)[1].lower() not in media.AUDIO_EXTS:
                continue
            if os.path.abspath(path) in known:
                continue
            if _probe_ok(path):
                continue
            target_dir = os.path.join(root, BROKEN_DIR)
            out.append(MoveEntry(
                asset_id=0, old_path=path,
                new_path=_unique_target(target_dir, name, reserved),
                role="broken", status="planned",
                reason=f"容器不可读(未下载完整?): {os.path.relpath(path, root)}",
            ))
    return out


def write_manifest(plan_obj: MovePlan, path: Optional[str] = None) -> str:
    """全量重写 manifest(条目少, 全量重写比增量追加更不容易写坏)。"""
    if path:
        plan_obj.manifest = path
    if not plan_obj.manifest:
        raise RuntimeError("manifest 路径为空")
    os.makedirs(os.path.dirname(os.path.abspath(plan_obj.manifest)), exist_ok=True)
    payload = {
        "schema": MANIFEST_SCHEMA,
        "root": plan_obj.root,
        "created_at": _now(),
        "entries": [asdict(e) for e in plan_obj.entries],
    }
    tmp = plan_obj.manifest + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, plan_obj.manifest)
    return plan_obj.manifest


def default_manifest_path(cfg: Config, root: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = os.path.basename(root.rstrip(os.sep)) or "audio"
    return os.path.join(cfg.output.dir, "reorg", f"manifest-{safe}-{stamp}.json")


def _move_sidecars(old_path: str, new_path: str) -> None:
    for suffix in SIDECAR_SUFFIXES:
        src = old_path + suffix
        if os.path.exists(src):
            os.replace(src, new_path + suffix)


def apply(plan_obj: MovePlan, db: Database, manifest: Optional[str] = None) -> MovePlan:
    """执行移动: 每条记录状态并重写 manifest, 失败逐条回滚。"""
    write_manifest(plan_obj, manifest or plan_obj.manifest)
    for entry in plan_obj.entries:
        if entry.status != "planned":
            continue
        if entry.asset_id == 0:      # 未入库的坏文件: 只动文件, 不碰库
            try:
                _move_file(entry)
                entry.status = "moved"
            except OSError as exc:
                entry.status = "failed"
                entry.reason = str(exc)
            write_manifest(plan_obj)
            continue
        try:
            _move_file(entry)
        except OSError as exc:
            entry.status = "failed"
            entry.reason = str(exc)
            write_manifest(plan_obj)
            continue
        try:
            db.update_asset_path(entry.asset_id, entry.new_path, commit=True)
        except Exception as exc:      # 库更新失败 -> 文件移回, 保持库/文件一致
            log.warning("更新库内路径失败, 回滚该条: %s", exc)
            try:
                os.replace(entry.new_path, entry.old_path)
                _move_sidecars(entry.new_path, entry.old_path)
            except OSError:           # pragma: no cover - 回滚也失败时保留现状
                log.error("回滚失败, 文件停在 %s", entry.new_path)
            entry.status = "failed"
            entry.reason = f"库更新失败: {exc}"
        else:
            entry.status = "moved"
        write_manifest(plan_obj)
    return plan_obj


def _move_file(entry: MoveEntry) -> None:
    old_dir = os.path.dirname(os.path.abspath(entry.old_path))
    new_dir = os.path.dirname(os.path.abspath(entry.new_path))
    if not os.path.exists(entry.old_path):
        raise OSError(f"源文件不存在: {entry.old_path}")
    os.makedirs(new_dir, exist_ok=True)
    if os.stat(entry.old_path).st_dev != os.stat(new_dir).st_dev:
        raise OSError("跨盘移动被拒绝(请先在同一磁盘内整理)")
    size = os.path.getsize(entry.old_path)
    os.replace(entry.old_path, entry.new_path)
    _move_sidecars(entry.old_path, entry.new_path)
    if os.path.getsize(entry.new_path) != size:
        # 已经替换过去了, 先搬回再抛错: 保证「抛错 = 文件仍在原位」,
        # 否则库里还是旧路径、文件却已在新目录, 回滚也找不到它。
        os.replace(entry.new_path, entry.old_path)
        _move_sidecars(entry.new_path, entry.old_path)
        raise OSError("移动后大小不一致")


def rollback(manifest: str, db: Database) -> tuple[int, int]:
    """按 manifest 把文件和库内路径还原; 返回 (成功, 失败)。"""
    with open(manifest, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ok = bad = 0
    for item in data.get("entries") or []:
        if item.get("status") != "moved":
            continue
        old_path = item.get("old_path") or ""
        new_path = item.get("new_path") or ""
        if not old_path or not new_path or not os.path.exists(new_path):
            bad += 1
            continue
        try:
            entry = MoveEntry(
                asset_id=int(item.get("asset_id") or 0),
                old_path=new_path, new_path=old_path, role=item.get("role") or "",
            )
            _move_file(entry)
            if entry.asset_id:
                db.update_asset_path(entry.asset_id, old_path, commit=True)
            ok += 1
        except Exception as exc:      # pragma: no cover - 文件系统异常
            log.warning("还原失败 %s: %s", new_path, exc)
            bad += 1
    return ok, bad


def describe(plan_obj: MovePlan) -> str:
    """终端摘要: 每个目标目录多少条、多少条待核对。"""
    from collections import Counter

    dirs = Counter(os.path.basename(os.path.dirname(e.new_path)) for e in plan_obj.entries)
    parts = [f"{name} {n}" for name, n in sorted(dirs.items(), key=lambda kv: -kv[1])]
    counts = plan_obj.counts()
    status = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    return f"root={plan_obj.root}; {status}; " + " / ".join(parts)
