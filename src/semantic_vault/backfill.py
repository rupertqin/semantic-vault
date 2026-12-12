"""回填画面判定: 有逐帧行框的只重判(零 OCR), 缺行框的才抽帧补事实。

分析时 ``process_video`` 已经会算事实并判定; 这个模块服务**老库**(分析时还没有
这些列的单元)和**规则变更**(``screen.version`` +1 后旧结论过期)。走独立命令而不是
``analyze --resume``: checkpoint 按 ``(idx,start,end)`` 跳过已算单元, 重跑 analyze
根本不会重算它们。

两条路径:

- 库里已有 ``ocr_frames``(逐帧行框) → 直接交给 :mod:`semantic_vault.screen` 重判,
  毫秒级、不碰视频, 换词表/调阈值不必重采帧;
- 没有行框 → 按资产分组打开一次 ``cv2.VideoCapture``, 逐单元连续 seek, 取与 analyze
  完全相同的采样帧(``sampling.max_frames``), 再由 ``textfacts`` 抽稀到
  ``ocr.video_frames`` —— 这样回填结果与「重新分析一遍」逐帧一致, 抽查才有意义。

并发: ``--jobs N`` 把资产分给 N 个进程, 每个进程自己开数据库连接(WAL 支持读写并发),
每 ``COMMIT_BATCH`` 条提交一次, 锁持有时间短; 断点续跑靠 ``screen_version`` 版本判据。
"""
from __future__ import annotations

import logging
import os
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import cv2

from . import db as dbmod
from . import features, media, screen, textfacts
from .config import Config
from .models import KIND_IMAGE, MediaUnit

log = logging.getLogger(__name__)

# 单资产连续失败这么多条就停手: 读不到画面/OCR 不可用时没必要把几百个单元跑一遍
MAX_CONSECUTIVE_FAILURES = 5
# 撞写锁时的重试(并发写库时偶发; 等一会儿再写, 别丢掉已经算好的判定)
LOCK_RETRIES = 3


@dataclass
class BackfillStats:
    units: int = 0        # 计划处理的单元数
    done: int = 0         # 真正写进库的(含重判)
    rejudged: int = 0     # 其中「有行框、零 OCR」的重判条数
    failed: int = 0       # 读帧/OCR/判定失败
    skipped: int = 0      # 音频单元等不适用的情况
    seconds: float = 0.0


def _group_by_asset(rows: Sequence[dict[str, Any]]) -> "dict[int, list[dict[str, Any]]]":
    """按资产分组, 保持 ``(asset_id, idx)`` 顺序(与 SQL 的 ORDER BY 一致)。"""
    groups: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(int(row["asset_id"]), []).append(row)
    return groups


def _split_tasks(
    rows: Sequence[dict[str, Any]], chunk: int
) -> list[list[dict[str, Any]]]:
    """先按资产分组, 再按条数切块——每块只含同一个资产的连续单元。

    按整部资产分任务时, 总时长由**最大的那部片**决定(一部 2400 条的 4K 片单进程要跑
    几小时, 其它进程早干完闲着)。切块后同一部片可以分给多个进程, 长尾被摊平;
    块内仍按 ``idx`` 顺序, 不改变判定的确定性。
    """
    chunk = max(1, int(chunk))
    blocks: list[list[dict[str, Any]]] = []
    for group in _group_by_asset(rows).values():
        for start in range(0, len(group), chunk):
            blocks.append(group[start:start + chunk])
    return blocks


def _unit_from_row(row: dict[str, Any]) -> MediaUnit:
    return MediaUnit(
        index=int(row["idx"]),
        start_time=row.get("start_time"),
        end_time=row.get("end_time"),
    )


def _image_frames(path: str) -> list[tuple[float, "Any"]]:
    """图片单元没有时间轴: 整张图当一帧(与 analyze 一致)。"""
    frame = media.read_image(path)
    return [(0.0, frame)] if frame is not None else []


def _write(db: dbmod.Database, row: dict[str, Any], facts: textfacts.TextFacts,
           verdict: screen.ScreenVerdict, *, write_facts: bool) -> None:
    """把一个单元的判定(必需)与事实(可选)写进库, 并立刻提交。

    逐条提交(而不是攒一批)是因为每条要算好几秒: 攒批会让本进程长时间占着写锁,
    并发的其它进程动辄等几十秒然后失败。UPDATE 是幂等的, 撞锁就重试。
    """
    unit_id = int(row["id"])
    for attempt in range(LOCK_RETRIES):
        try:
            if write_facts:
                db.update_unit_facts(unit_id, facts.text_lines, facts.ocr_frames)
            db.update_unit_screen(
                unit_id,
                is_ad=verdict.is_ad,
                ad_hits=verdict.ad_hits,
                text_card=verdict.text_card,
                text_level=verdict.text_level,
                has_subtitle=verdict.has_subtitle,
                subtitle_band=verdict.subtitle_band,
                screen_version=verdict.version,
            )
            # 判定变了，字幕标签跟着改；人工标签优先，不会被覆盖。
            db.set_unit_subtitle_tag(unit_id, verdict.has_subtitle)
            db.commit()
            return
        except sqlite3.OperationalError as exc:
            db.rollback()
            if "locked" not in str(exc).lower() or attempt == LOCK_RETRIES - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def _rejudge(db: dbmod.Database, row: dict[str, Any], cfg: Config) -> bool:
    """库里已有行框: 只重判, 不抽帧。成功返回 True。"""
    verdict = screen.judge(
        row.get("ocr_frames") or "", row.get("text_score"), cfg.screen,
        content=row.get("content") or "",
    )
    if not verdict.version:
        return False
    _write(db, row, textfacts.TextFacts(), verdict, write_facts=False)
    return True


def _backfill_asset(
    db_path: str,
    path: str,
    kind: str,
    rows: list[dict[str, Any]],
    cfg: Config,
) -> BackfillStats:
    """处理一个资产(或其一块)的待补单元; 自己开连接与句柄。

    ``rows`` 是同一资产的连续单元, 可能只是该资产的一段(见 ``_split_tasks``):
    单元之间互不依赖, 拆块不改变结果。
    """
    stats = BackfillStats(units=len(rows))
    started = time.time()
    name = os.path.basename(path)
    # 已有行框的单元不碰视频: 先把这批零成本重判掉(规则升级时占绝大多数)
    pending = [row for row in rows if not (row.get("ocr_frames") or "").strip()]
    rejudge = [row for row in rows if (row.get("ocr_frames") or "").strip()]

    with dbmod.Database(db_path) as db:
        for row in rejudge:
            if _rejudge(db, row, cfg):
                stats.done += 1
                stats.rejudged += 1
            else:
                stats.failed += 1
        db.commit()   # 每条已在 _write 里提交过, 这里只是兜底收尾
    if not pending:
        stats.seconds = time.time() - started
        return stats

    if kind == KIND_IMAGE:
        frames = _image_frames(path)
        if not frames:
            log.warning("回填跳过 %s: 读不到图片", name)
            stats.failed += len(pending)
            stats.seconds = time.time() - started
            return stats
        with dbmod.Database(db_path) as db:
            for n, row in enumerate(pending, 1):
                facts = textfacts.analyze_frames(frames, cfg.ocr)
                verdict = screen.judge(
                    facts.ocr_frames, row.get("text_score"), cfg.screen,
                    content=row.get("content") or "",
                )
                if not verdict.version:
                    stats.failed += 1
                else:
                    _write(db, row, facts, verdict, write_facts=True)
                    stats.done += 1
        stats.seconds = time.time() - started
        return stats

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        log.warning("回填跳过 %s: 打不开视频", name)
        cap.release()
        stats.failed += len(pending)
        stats.seconds = time.time() - started
        return stats

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0     # 与 analyze 同口径: cv2 帧率
    consecutive = 0
    try:
        with dbmod.Database(db_path) as db:
            for n, row in enumerate(pending, 1):
                scene = _unit_from_row(row)
                samples = features.sample_scene_frames(cap, scene, fps, cfg.sampling)
                facts = textfacts.analyze_frames(samples, cfg.ocr)
                verdict = screen.judge(
                    facts.ocr_frames, row.get("text_score"), cfg.screen,
                    content=row.get("content") or "",
                )
                if not verdict.version:
                    stats.failed += 1
                    consecutive += 1
                    if consecutive >= MAX_CONSECUTIVE_FAILURES:
                        log.warning(
                            "回填 %s: 连续 %d 个单元算不出画面判定, 停手(剩 %d 条留给下次)",
                            name, consecutive, len(pending) - n,
                        )
                        stats.skipped += len(pending) - n
                        break
                else:
                    consecutive = 0
                    _write(db, row, facts, verdict, write_facts=True)
                    stats.done += 1
                if n % 20 == 0:
                    log.info(
                        "回填 %s: %d/%d (%d 条已写)", name, n, len(pending), stats.done
                    )
    finally:
        cap.release()
    stats.seconds = time.time() - started
    return stats


def run(
    cfg: Config,
    *,
    asset_id: Optional[int] = None,
    limit: int = 0,
    force: bool = False,
    jobs: int = 0,
) -> BackfillStats:
    """补事实 + 重判; 返回汇总统计。

    参数:
        cfg: 配置(用到 ``sampling`` / ``ocr`` / ``screen`` / ``database``)
        asset_id: 只处理某个资产; None = 全库
        limit: 最多处理多少条(按 asset_id, idx 顺序)
        force: 已判过的也重算(换了取帧策略/分辨率时用; 只改阈值不必 force, 版本够了)
        jobs: 并发进程数; 0 = 用 ``screen.backfill_jobs``(命令行 -j 覆盖它)。
            任务按 ``screen.backfill_chunk`` 条一块切分, 同一部片可分给多个进程并行。
    """
    db_path = dbmod.db_path(cfg)
    version = int(cfg.screen.version)
    with dbmod.Database(db_path) as db:
        rows = db.units_missing_screen(asset_id, limit=limit, force=force, version=version)
        done_before, total = db.screen_coverage(version)
    # 音频单元没有画面, 不适用(也不该让覆盖率永远差这几百条)
    rows = [r for r in rows if r.get("asset_kind") != "audio"]
    if not rows:
        log.info("没有需要补/重判的单元(已判 %d/%d, 规则版本 v%d)", done_before, total, version)
        # 判定本身不用重跑，但旧版标签可能还按像素阈值写成「有字幕」，顺手校正。
        with dbmod.Database(db_path) as db:
            changed = db.reconcile_subtitle_tags(cfg.screen)
        if changed:
            log.info("字幕标签校正: %d 条(按已有画面判定)", changed)
        return BackfillStats()

    workers = max(1, int(jobs or 0) or int(cfg.screen.backfill_jobs))
    blocks = _split_tasks(rows, cfg.screen.backfill_chunk)
    rejudge = sum(1 for r in rows if (r.get("ocr_frames") or "").strip())
    log.info(
        "回填画面判定: %d 个单元(已有行框直接重判 %d, 需抽帧 %d), %d 个资产 %d 块%s, 并发 %d",
        len(rows), rejudge, len(rows) - rejudge, len(_group_by_asset(rows)), len(blocks),
        ", 强制重算" if force else "", workers,
    )

    started = time.time()
    total_stats = BackfillStats(units=len(rows))
    tasks = [
        (db_path, block[0].get("asset_path") or "", block[0].get("asset_kind") or "", block, cfg)
        for block in blocks
    ]

    def _merge(stats: BackfillStats) -> None:
        total_stats.done += stats.done
        total_stats.rejudged += stats.rejudged
        total_stats.failed += stats.failed
        total_stats.skipped += stats.skipped

    if workers == 1 or len(tasks) == 1:
        for task in tasks:
            _merge(_backfill_asset(*task))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_backfill_asset, *task) for task in tasks]
            for future in as_completed(futures):
                try:
                    _merge(future.result())
                except Exception as exc:       # 单个资产炸掉不影响其它资产
                    log.warning("回填进程失败: %s: %s", type(exc).__name__, exc)
                    total_stats.failed += 1
    total_stats.seconds = time.time() - started

    with dbmod.Database(db_path) as db:
        # 本次重判过的单元已在 _write 里同步；这里再兜一次旧库里按像素阈值写错的标签。
        changed = db.reconcile_subtitle_tags(cfg.screen)
        done_after, total = db.screen_coverage(version)
    if changed:
        log.info("字幕标签校正: %d 条(按已有画面判定)", changed)
    log.info(
        "回填完成: 写入 %d(其中零 OCR 重判 %d), 失败 %d, 跳过 %d, 耗时 %.1fs; "
        "覆盖率 %d/%d (v%d)",
        total_stats.done, total_stats.rejudged, total_stats.failed, total_stats.skipped,
        total_stats.seconds, done_after, total, version,
    )
    if total_stats.failed or total_stats.skipped:
        log.warning(
            "有 %d 条没算成功(读帧/OCR 失败), 直接重跑同一命令即可从缺口继续",
            total_stats.failed + total_stats.skipped,
        )
    return total_stats
