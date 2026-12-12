"""命令行入口。"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import random
import shutil
import sys
import tempfile
import time
from typing import Callable, Optional

from . import __version__
from . import db as dbmod
from . import media
from . import output
from . import search as searchmod
from .config import Config, embedding_key
from .models import KIND_AUDIO, KIND_IMAGE, KIND_LABELS, KIND_VIDEO, MediaUnit

log = logging.getLogger("semantic_vault")

_COMMANDS = {
    "analyze", "detect", "list", "units", "scenes", "tags", "export", "extract",
    "delete", "search", "reindex-search", "scan-ads", "events", "label",
    "thumbs", "gallery", "caption", "caption-ab", "ocr-facts", "retag",
    "audio-embed", "audio-encode", "catalog", "organize", "tag-audit", "tag-rules",
}
# 旧命令名 -> 新命令: 解析层只有 analyze(含库内 ref) 与 retag(库内重算) 两个入口,
# 这里保留别名并提示一次, 避免旧脚本/肌肉记忆直接失效。
_RENAMED = {"audio-role": "retag", "audio-tag": "analyze"}
_KIND_CHOICES = (KIND_VIDEO, KIND_AUDIO, KIND_IMAGE)


def _expand(paths: list[str]) -> list[str]:
    out: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            for ext in media.ALL_EXTS:
                out.extend(glob.glob(os.path.join(p, "**", f"*{ext}"), recursive=True))
        else:
            out.append(p)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="semantic-vault",
        description=(
            "媒体资产语义化: 视频切片、音频切段、图片解析, 统一标签与检索"
            "(源文件保持原位, 不移动/复制)。"
        ),
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("-c", "--config", help="YAML 配置文件路径")
    p.add_argument("-o", "--output", help="输出目录(覆盖 config 中的 output.dir)")
    p.add_argument("--extract", action="store_true", help="analyze 时用 ffmpeg 实际切出片段")
    p.add_argument(
        "-j", "--jobs", type=int, default=None,
        help="并发数(ocr-facts 用; 不给则取 config 的 screen.backfill_jobs)",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    p.add_argument("--tag", help="按标签过滤(配合 list / units / export / search)")
    p.add_argument("--kind", choices=_KIND_CHOICES, help="按媒体类型过滤: video/audio/image")
    p.add_argument(
        "--format", choices=["csv", "json"],
        help="输出格式(export 默认 csv, catalog 默认 json; 想让下游校验版本就用 json)",
    )
    p.add_argument("--out", help="export 输出文件路径")
    # 结构化筛选(units / search / export 通用)
    p.add_argument("--shot-type", help="按运镜分类过滤: static/smooth/dynamic")
    p.add_argument("--content", help="按内容分类过滤: talking_head/title_card/text_overlay/b_roll")
    p.add_argument("--min-duration", type=float, help="最短时长(秒)")
    p.add_argument("--max-duration", type=float, help="最长时长(秒)")
    p.add_argument(
        "--limit", type=int,
        help="search 返回条数上限 / caption、ocr-facts 最多处理条数",
    )
    # 广告事件(Release 2)
    p.add_argument("--exclude-ads", action="store_true", help="排除落在广告事件内的单元")
    p.add_argument("--status", help="events/label: 事件状态 detected/needs_review/confirmed/rejected")
    p.add_argument("--note", help="label: 备注")
    p.add_argument("--dry-run", action="store_true", help="scan-ads: 只输出候选, 不写库")
    p.add_argument("--no-vlm", action="store_true", help="scan-ads: 跳过 VLM 复核")
    p.add_argument("--max-keyframes", type=int, help="scan-ads: 单资产最多处理的关键帧数")
    p.add_argument(
        "--force", action="store_true",
        help="thumbs: 重新生成已有缩略图; ocr-facts: 已判过的单元也重新抽帧重算",
    )
    # caption 重跑(换 prompt / 词表后重建; 也可只跑候选池里的若干单元)
    p.add_argument(
        "--redo", action="store_true",
        help="caption: 重跑已有机器描述(整体替换 vlm 标签, 人工描述不动)",
    )
    p.add_argument("--ids", help="caption: 只跑指定单元 id, 逗号分隔, 如 12,34")
    p.add_argument("--ids-file", help="caption: 从文件读单元 id(逗号/换行分隔)")
    p.add_argument(
        "--sample", type=int, metavar="N",
        help="caption: 从候选里随机抽 N 条(固定种子, 可复现; 避免只试到同一部片)",
    )
    p.add_argument(
        "--dump", metavar="FILE",
        help="caption: 逐条把原始输出写成 jsonl(核对 prompt/截断, 便于人工抽查)",
    )
    p.add_argument(
        "--frames", type=int, metavar="N",
        help="caption: 每单元抽帧数(1=中点单帧, 3=20%%/50%%/80%% 三帧多数投票)",
    )
    p.add_argument(
        "--no-write", action="store_true",
        help="caption/caption-ab: 只读库、不写标注(实验阶段用, 结果只能经 --dump 拿到)",
    )
    # A/B 实验(caption-ab): 抽样种子/变体/盲评打分
    p.add_argument(
        "--seed", type=int, default=0,
        help="caption-ab: 抽样种子(默认 0, 同一种子抽到的永远是同一批)",
    )
    p.add_argument(
        "--variants",
        help="caption-ab: 逗号分隔的提示词变体, 默认 base,no_examples,balanced",
    )
    p.add_argument(
        "--score", metavar="CSV",
        help="caption-ab: 人工打分 CSV -> score-report.md(需同时给 --key)",
    )
    p.add_argument(
        "--from-raw", metavar="JSONL",
        help="caption-ab: 用当前解析器重算已有 raw.jsonl 的指标(不跑模型、不读库)",
    )
    p.add_argument(
        "--key", metavar="CSV",
        help="caption-ab: 盲评映射表(只有汇总脚本读它, 打分的人不该看到)",
    )
    p.add_argument(
        "--commit", action="store_true",
        help="tag-rules: 真正写库(默认只打印将要写入的计划)",
    )
    p.add_argument("-y", "--yes", action="store_true", help="delete: 跳过确认直接删除")
    p.add_argument("--no-caption", action="store_true", help="analyze: 跳过语义描述(快几十倍)")
    p.add_argument(
        "--resume", action="store_true",
        help="analyze: 断点续跑(checkpoint 里已算完的单元直接复用, 不重跑 VLM)",
    )
    p.add_argument(
        "--no-clap",
        action="store_true",
        help="analyze: 跳过 CLAP 音频标签(不加载模型/不下载权重, 只做 DSP 特征)",
    )
    p.add_argument(
        "--audio-text", help="search: 用自然语言找音频(CLAP 向量检索, 需装 audio 依赖)"
    )
    # 音频用途(retag / organize)
    p.add_argument(
        "--set", action="append", metavar="REF=ROLE",
        help="retag: 人工指定用途(可多次), 如 'bgm.mp3=music' 或 '12=sfx'",
    )
    p.add_argument(
        "--min-score", type=float, help="retag: 覆盖用途判定最低相似度(校准用)"
    )
    p.add_argument(
        "--min-margin", type=float, help="retag: 覆盖用途判定前两名最小差值(校准用)"
    )
    p.add_argument(
        "--review", action="store_true",
        help="retag: 只列出待人工核对的标签(两个候选 + 分差), 不写库",
    )
    p.add_argument(
        "--refresh-embeddings", action="store_true",
        help="retag: 顺便按当前窗口策略重算音频向量(换口径/新增多窗口后必须跑一次)",
    )
    p.add_argument(
        "--role", help="catalog: 只导出某个用途的素材(music/sfx/ambience/transition)"
    )
    p.add_argument(
        "--root", help="organize: 只整理该目录下的音频(默认由库内路径自动推断)"
    )
    p.add_argument(
        "--apply", action="store_true", help="organize: 真正移动文件(默认只出计划)"
    )
    p.add_argument(
        "--rollback", metavar="MANIFEST",
        help="organize: 按 manifest 把文件与库内路径还原",
    )
    # CLAP 中间产物导出(audio-embed / audio-encode)
    p.add_argument(
        "--text", action="append", metavar="TEXT",
        help="audio-encode: 要编码的文本(可多次), 与音频向量同空间",
    )
    p.add_argument(
        "--texts-file",
        help="audio-encode: 从文件读文本, 一行一条(故事段落长文本用这个)",
    )

    p.add_argument(
        "command",
        nargs="?",
        default="analyze",
        help=(
            "analyze(默认)/detect/list/units/scenes/retag/audio-embed/"
            "audio-encode/catalog/organize/tags/export/extract/delete/search/"
            "reindex-search/scan-ads/events/label/thumbs/gallery/caption/"
            "caption-ab/ocr-facts/tag-audit/tag-rules"
        ),
    )
    p.add_argument(
        "inputs",
        nargs="*",
        help=(
            "analyze/detect: 媒体文件/目录/库内 id(单元或资产); "
            "delete: 资产 id / 文件路径 / 目录; "
            "units/export/extract: 资产 id 或路径"
        ),
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    cfg = Config.from_file(args.config)
    if args.output:
        cfg.output.dir = args.output
    if args.extract:
        cfg.output.extract = True
    if args.jobs:
        cfg.jobs = args.jobs

    command = args.command
    if command in _RENAMED:
        print(f"命令已改名: {command} -> {_RENAMED[command]}", file=sys.stderr)
        command = _RENAMED[command]
    if command not in _COMMANDS:
        # 不带子命令的裸媒体路径 -> 视为 analyze
        args.inputs = [command, *args.inputs]
        command = "analyze"

    handler: Callable[[argparse.Namespace, Config], int] = {
        "analyze": _cmd_analyze,
        "detect": _cmd_detect,
        "list": _cmd_list,
        "units": _cmd_units,
        "scenes": _cmd_units,          # 旧命令名, 保留为别名
        "tags": _cmd_tags,
        "export": _cmd_export,
        "extract": _cmd_extract,
        "delete": _cmd_delete,
        "search": _cmd_search,
        "reindex-search": _cmd_reindex_search,
        "scan-ads": _cmd_scan_ads,
        "events": _cmd_events,
        "label": _cmd_label,
        "thumbs": _cmd_thumbs,
        "gallery": _cmd_gallery,
        "caption": _cmd_caption,
        "caption-ab": _cmd_caption_ab,
        "ocr-facts": _cmd_ocr_facts,
        "retag": _cmd_retag,
        "audio-embed": _cmd_audio_embed,
        "audio-encode": _cmd_audio_encode,
        "catalog": _cmd_catalog,
        "organize": _cmd_organize,
        "tag-audit": _cmd_tag_audit,
        "tag-rules": _cmd_tag_rules,
    }[command]
    return handler(args, cfg)


def _require_inputs(args: argparse.Namespace, usage: str) -> Optional[str]:
    if not args.inputs:
        print(f"缺少参数, 用法: {usage}", file=sys.stderr)
        return None
    return args.inputs[0]


# ---- 处理 ----
def _cmd_analyze(args: argparse.Namespace, cfg: Config) -> int:
    from . import caption as captionmod
    from . import clap as clapmod
    from .pipeline import process_asset

    if args.no_caption:
        cfg.caption.enabled = False
        log.info("已跳过语义描述(--no-caption), 只做 CV 标签; 之后可用 caption 命令补齐")
    if args.no_clap:
        cfg.audio.clap.enabled = False
        log.info("已跳过 CLAP 音频标签(--no-clap), 只做 DSP 特征; 之后可用 retag 补齐")
    inputs = _resolve_db_refs(cfg, _expand(args.inputs))
    if not inputs:
        print(
            "未找到输入媒体, 用法: semantic-vault analyze <视频/音频/图片 / 目录 / 库内 id>",
            file=sys.stderr,
        )
        return 1
    # 模型只加载一次(目录里几百张图也不会重复加载);
    # 只按实际出现的媒体类型加载, 避免纯视频目录白白 import torch / 加载 CLAP
    kinds = {media.kind_for(p) for p in inputs}
    caption_model = (
        captionmod.load_model(cfg.caption)
        if cfg.caption.enabled and kinds & {KIND_VIDEO, KIND_IMAGE}
        else None
    )
    clap_model = (
        clapmod.load_model(cfg.audio.clap)
        if cfg.audio.clap.enabled and KIND_AUDIO in kinds
        else None
    )
    total = len(inputs)
    failed: list[tuple[str, str]] = []
    for n, p in enumerate(inputs, 1):
        if total > 1:
            # 批量时先打一行进度, 日志被重定向到文件后也能看出跑到哪了
            log.info("===== [%d/%d] %s =====", n, total, os.path.basename(p))
        try:
            process_asset(p, cfg, caption_model, clap_model, resume=bool(args.resume))
        except FileNotFoundError as exc:
            # 路径被 shell/剪贴板改写(& 空格 括号 全角标点)时最常见
            log.error("%s", exc)
            failed.append((p, str(exc)))
        except Exception as exc:  # noqa: BLE001 - 单个文件出错不该毁掉整批(几小时的活)
            log.exception("处理失败(跳过): %s", p)
            failed.append((p, str(exc)))
    if failed:
        log.warning("完成 %d/%d, 失败 %d 个:", total - len(failed), total, len(failed))
        for p, msg in failed:
            log.warning("  %s -> %s", p, msg)
    return 1 if failed else 0


def _cmd_detect(args: argparse.Namespace, cfg: Config) -> int:
    from . import detection, subshot
    import cv2

    inputs = _expand(args.inputs)
    if not inputs:
        print("未找到输入视频, 用法: semantic-vault detect <视频文件或目录>", file=sys.stderr)
        return 1
    for p in inputs:
        kind = media.kind_for(p)
        if kind != KIND_VIDEO:
            log.warning("跳过非视频资产(%s): %s", kind or "unknown", p)
            continue
        scenes = detection.detect_scenes(p, cfg.detection)
        if cfg.subshot.enabled:
            cap = cv2.VideoCapture(p)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 1.0
            scenes = subshot.split_subshots(cap, scenes, fps, cfg.sampling, cfg.subshot)
            cap.release()
        print(f"{p}: {len(scenes)} 个场景")
        for sc in scenes:
            print(
                f"  #{sc.index:03d}  {sc.start_time or 0:9.2f}s -> "
                f"{sc.end_time or 0:9.2f}s  ({(sc.duration or 0):6.2f}s)"
            )
        print(_scene_stats(scenes))
    return 0


def _scene_stats(scenes) -> str:
    """场景时长统计 + 分布直方图, 便于一眼判断欠切/过切。"""
    if not scenes:
        return "  (无场景)"
    import statistics

    durs = [sc.duration or 0.0 for sc in scenes]
    lines = [
        "  时长统计: min={:.1f}s  max={:.1f}s  平均={:.1f}s  中位={:.1f}s".format(
            min(durs), max(durs), statistics.mean(durs), statistics.median(durs)
        )
    ]
    bounds = [
        ("<1s", 0.0, 1.0),
        ("1-3s", 1.0, 3.0),
        ("3-8s", 3.0, 8.0),
        ("8-30s", 8.0, 30.0),
        ("30-120s", 30.0, 120.0),
        (">120s", 120.0, None),
    ]
    rows = []
    for label, lo, hi in bounds:
        cnt = sum(1 for d in durs if d >= lo and (hi is None or d < hi))
        rows.append((label, cnt))
    maxc = max((c for _, c in rows), default=0) or 1
    lines.append("  时长分布:")
    for label, cnt in rows:
        bar = "#" * int(round(cnt / maxc * 40)) if cnt else "-"
        lines.append(f"    {label:>7}  {cnt:3d}  {bar}")
    return "\n".join(lines)


# ---- 查询 ----
def _cmd_list(args: argparse.Namespace, cfg: Config) -> int:
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        assets = db.list_assets(tag=args.tag, kind=args.kind)
    if not assets:
        print("数据库暂无资产, 先用 semantic-vault analyze <文件或目录> 入库")
        return 0
    print(f"{'id':>4}  {'类型':>4}  {'单元数':>5}  {'时长':>8}  {'规格':>11}  名称")
    for a in assets:
        dur = f"{a['duration']:.2f}" if a["duration"] is not None else "-"
        if a["kind"] == KIND_AUDIO:
            spec = f"{a['sample_rate'] or '?'}Hz/{a['channels'] or '?'}ch"
        else:
            spec = f"{a['width']}x{a['height']}"
        print(
            f"{a['id']:>4}  {KIND_LABELS.get(a['kind'], a['kind']):>4}  "
            f"{a['unit_count']:>5}  {dur:>8}  {spec:>11}  {a['name']}"
        )
    return 0


def _cmd_units(args: argparse.Namespace, cfg: Config) -> int:
    ref = _require_inputs(args, "semantic-vault units <资产 id 或路径> [--tag 标签]")
    if ref is None:
        return 1
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        asset_id = db.resolve_asset(ref)
        if asset_id is None:
            print(f"未找到资产: {ref}", file=sys.stderr)
            return 1
        asset = db.get_asset(asset_id)
        units = _units_for_asset(db, asset_id, args)
        units = _drop_ads(db, units, args.exclude_ads)
    print(f"{asset['name']}({KIND_LABELS.get(asset['kind'], asset['kind'])})共 {len(units)} 个单元")
    for u in units:
        print(_format_unit_line(u, show_asset=False))
        if u.get("description"):
            print(f"      {_one_line(u['description'])}")
        if u.get("ocr_text"):
            print(f"      OCR: {_one_line(u['ocr_text'])}")
    return 0


def _filter_kwargs(args: argparse.Namespace) -> dict:
    """把命令行筛选参数收敛成 db.search_units 的关键字。"""
    return {
        "tag": args.tag,
        "shot_type": args.shot_type,
        "content": args.content,
        "min_duration": args.min_duration,
        "max_duration": args.max_duration,
    }


def _has_extra_filters(args: argparse.Namespace) -> bool:
    return any(
        (
            args.shot_type,
            args.content,
            args.min_duration is not None,
            args.max_duration is not None,
        )
    )


def _units_for_asset(db: "dbmod.Database", asset_id: int, args: argparse.Namespace) -> list[dict]:
    if args.kind:
        # 单元属于哪类媒体由所在资产决定, 所以要显式比对, 不能让 --kind 静默失效
        asset = db.get_asset(asset_id)
        actual = asset["kind"] if asset else None
        if actual != args.kind:
            print(
                f"资产 {asset_id} 的类型是 {actual or '未知'}, 不是 {args.kind}, 无匹配单元",
                file=sys.stderr,
            )
            return []
    if _has_extra_filters(args):
        return db.search_units(asset_id=asset_id, limit=1_000_000, **_filter_kwargs(args))
    return db.list_units(asset_id, tag=args.tag)


def _format_unit_line(s: dict, show_asset: bool = True) -> str:
    marks = []
    if s.get("user_tags"):
        marks.append("人工")
    src = s.get("description_source")
    if src:
        marks.append(str(src))
    mark = f" [{'/'.join(marks)}]" if marks else ""
    start, end = s.get("start_time"), s.get("end_time")
    span = "        —        " if start is None or end is None else f"{start:8.2f}s -> {end:8.2f}s"
    dur = f"{s['duration']:6.2f}s" if s.get("duration") is not None else "     —"
    if show_asset:
        # 检索结果跨资产, 需要 unit_id(后续 label 用) + 资产名 + 该资产内序号
        kind = KIND_LABELS.get(s.get("kind") or "", "")
        head = f"id{s['id']:>4}  {kind}  {(s.get('asset_name') or '?'):<24} #{s['idx']:03d}"
    else:
        head = f"#{s['idx']:03d}"
    return (
        f"  {head}  {span}  ({dur})  "
        f"[{s.get('content') or '-':>12}]  {','.join(s.get('tags') or [])}{mark}"
    )


def _one_line(text: str) -> str:
    """描述是多行结构化文本, 列表展示时压成单行。"""
    return " / ".join(part.strip() for part in (text or "").splitlines() if part.strip())


def _cmd_tags(args: argparse.Namespace, cfg: Config) -> int:
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        tags = db.list_tags()
    if not tags:
        print("暂无标签")
        return 0
    current = None
    for t in tags:
        if t["category"] != current:
            current = t["category"]
            print(f"\n[{current}]")
        print(f"  {t['name']:<8} (使用 {t['cnt']} 次)")
    return 0


def _cmd_export(args: argparse.Namespace, cfg: Config) -> int:
    ref = _require_inputs(
        args, "semantic-vault export <资产 id 或路径> [--format csv|json] [--out 路径]"
    )
    if ref is None:
        return 1
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        asset_id = db.resolve_asset(ref)
        if asset_id is None:
            print(f"未找到资产: {ref}", file=sys.stderr)
            return 1
        asset = db.get_asset(asset_id)
        units = _units_for_asset(db, asset_id, args)
        units = _drop_ads(db, units, args.exclude_ads)

    fmt = args.format or "csv"       # export 的历史默认是 csv, 未显式指定时保持
    ext = "json" if fmt == "json" else "csv"
    if args.out:
        out_path = args.out
    else:
        out_path = os.path.join(output.output_dir(cfg, asset["name"]), f"units.{ext}")
    output.export_rows(units, out_path, fmt)
    print(f"已导出 {len(units)} 个单元到 {out_path}")
    return 0


# ---- 检索 ----
def _cmd_search(args: argparse.Namespace, cfg: Config) -> int:
    query = " ".join(args.inputs).strip()
    if not query and not args.audio_text and not (args.tag or args.kind or _has_extra_filters(args)):
        print(
            "用法: semantic-vault search <关键词...> [--tag 标签] [--kind audio] "
            "[--audio-text 描述] [--limit N]",
            file=sys.stderr,
        )
        return 1
    limit = int(args.limit or cfg.search.default_limit)
    limit = max(1, min(limit, int(cfg.search.max_limit)))

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        if args.audio_text:
            from . import clap as clapmod

            pack = clapmod.load_model(cfg.audio.clap)
            if pack is None:
                print(
                    "音频语义检索不可用: 需要安装 audio 依赖 "
                    '(pip install -e ".[audio]") 并已生成音频向量',
                    file=sys.stderr,
                )
                return 1
            rows = clapmod.search_units(db, args.audio_text, pack, cfg.audio.clap, limit=limit)
            if args.kind:
                rows = [r for r in rows if r.get("kind") == args.kind]
            if args.tag:
                rows = [r for r in rows if args.tag in (r.get("tags") or [])]
        else:
            synonyms = searchmod.build_synonyms(cfg.search.synonyms)
            # 排除广告时多取一些, 过滤后再截断, 避免结果条数明显变少
            fetch = limit * 4 if args.exclude_ads else limit
            rows = db.search_units(
                query, synonyms=synonyms, limit=fetch, kind=args.kind, **_filter_kwargs(args)
            )
            rows = _drop_ads(db, rows, args.exclude_ads)[:limit]
        if args.out:
            output.export_rows(rows, args.out, args.format)

    if not rows:
        print(f"没有匹配的单元: {args.audio_text or query or '(仅筛选条件)'}")
    else:
        print(f"命中 {len(rows)} 个单元")
        for s in rows:
            print(_format_unit_line(s))
            if s.get("semantic_score") is not None:
                print(f"        (相似度 {s['semantic_score']})")
            if s.get("description"):
                print(f"        {_one_line(s['description'])}")
    if args.out:
        print(f"已导出到 {args.out}")
    return 0


def _cmd_reindex_search(args: argparse.Namespace, cfg: Config) -> int:
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        count = db.reindex_search()
        if not db.fts_enabled:
            print("警告: 当前 SQLite 未启用 FTS5, 检索将降级为 LIKE", file=sys.stderr)
    print(f"已重建 {count} 个单元的检索索引")
    return 0


# ---- 广告事件 ----
def _drop_ads(db: "dbmod.Database", rows: list[dict], exclude: bool) -> list[dict]:
    if not exclude or not rows:
        return rows
    from .events import ad_unit_ids

    blocked = ad_unit_ids(db)
    return [r for r in rows if int(r.get("id") or 0) not in blocked]


def _remove_images(directory: str) -> None:
    """只删本次扫描产生的 .jpg, 再删空目录(不做递归强删)。"""
    if not os.path.isdir(directory):
        return
    for name in os.listdir(directory):
        if name.endswith(".jpg"):
            try:
                os.remove(os.path.join(directory, name))
            except OSError:
                pass
    try:
        os.rmdir(directory)
    except OSError:
        pass


def _cmd_scan_ads(args: argparse.Namespace, cfg: Config) -> int:
    from . import ads as adsmod
    from . import caption as captionmod
    from . import events as eventsmod

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        asset_ids: list[int] = []
        if args.inputs:
            for ref in args.inputs:
                aid = db.resolve_asset(ref)
                if aid is None:
                    print(f"未找到资产(先 analyze 入库): {ref}", file=sys.stderr)
                else:
                    asset_ids.append(aid)
        else:
            asset_ids = [
                int(a["id"]) for a in db.list_assets() if a["kind"] == KIND_VIDEO
            ]
        asset_ids = [
            aid for aid in asset_ids
            if (db.get_asset(aid) or {}).get("kind") == KIND_VIDEO
        ]
        if not asset_ids:
            print(
                "没有可扫描的视频资产, 用法: semantic-vault scan-ads [资产 id 或路径]",
                file=sys.stderr,
            )
            return 1

        ffmpeg, ffprobe = adsmod.find_ffmpeg(cfg.output.ffmpeg)
        model_pack = None
        if not args.no_vlm and cfg.ads.vlm_review and cfg.caption.enabled:
            model_pack = captionmod.load_model(cfg.caption)
        ads_root = os.path.join(cfg.output.dir, "ads")
        os.makedirs(ads_root, exist_ok=True)
        total = 0
        for aid in asset_ids:
            asset = db.get_asset(aid)
            if asset is None:
                continue
            units = db.list_units(aid)
            cuts = [u["start_time"] for u in units if u.get("start_time") is not None]
            if units and units[-1].get("end_time") is not None:
                cuts.append(units[-1]["end_time"])
            captions = [
                (u["start_time"], u["description"])
                for u in units
                if u.get("description") and u.get("start_time") is not None
            ]
            # 关键帧是临时产物(一部片可能上千张), 放系统临时目录, 扫完就删
            work = tempfile.mkdtemp(prefix=f"sv_ads_{aid}_")
            result = adsmod.scan_video(
                asset["path"], cfg.ads, ocr_cfg=cfg.ocr, cuts=cuts, captions=captions,
                work_dir=work, ffmpeg=ffmpeg, ffprobe=ffprobe,
                limit=args.max_keyframes or 0,
            )
            _remove_images(work)

            if args.dry_run:
                payload = {
                    "asset": asset["name"],
                    **result.summary(),
                    "candidates": [
                        {
                            "start": c.start, "end": c.end, "confidence": c.confidence,
                            "subtype": c.subtype, "score": c.score,
                            "keywords": c.keywords[:12],
                        }
                        for c in result.candidates
                    ],
                }
                print(json.dumps(payload, ensure_ascii=False, indent=2))
                continue

            if result.candidates and model_pack:
                review_dir = os.path.join(ads_root, f"review_{aid}")
                adsmod.review_candidates(
                    asset["path"], result.candidates, model_pack, cfg.caption, cfg.ads,
                    review_dir, ffmpeg=ffmpeg,
                )
            ids = eventsmod.save_candidates(
                db, aid, result.candidates,
                min_clip_overlap=cfg.ads.min_clip_overlap,
                model=cfg.caption.model if model_pack else "",
            )
            total += len(ids)
            print(
                f"{asset['name']}: 关键帧 {result.frames}, 命中帧 {result.hits}, "
                f"候选 {len(result.candidates)}, 新增事件 {len(ids)}, 耗时 {result.seconds:.1f}s"
            )
        if not args.dry_run:
            print(f"共扫描 {len(asset_ids)} 个视频, 新增 {total} 个广告事件")
    return 0


def _cmd_events(args: argparse.Namespace, cfg: Config) -> int:
    from . import events as eventsmod

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        asset_id = None
        if args.inputs:
            asset_id = db.resolve_asset(args.inputs[0])
            if asset_id is None:
                print(f"未找到资产: {args.inputs[0]}", file=sys.stderr)
                return 1
        rows = eventsmod.list_events(db, asset_id=asset_id, status=args.status)
    if not rows:
        print("暂无广告事件, 先跑 semantic-vault scan-ads")
        return 0
    print(f"共 {len(rows)} 个事件")
    for e in rows:
        src = "*" if e.get("status_source") == "user" else " "
        print(
            f"  {src}id{e['id']:>4}  {e['start']:8.2f}s -> {e['end']:8.2f}s  "
            f"[{e['status'] or '-':>12}]  conf={e.get('confidence') or 0:.2f}  "
            f"units={e['unit_count']}  {e.get('subtype') or '-':<9} {e.get('asset_name') or ''}"
        )
        if e.get("keywords"):
            print(f"        线索: {e['keywords']}")
        if e.get("note"):
            print(f"        备注: {e['note']}")
    return 0


def _caption_ids(args: argparse.Namespace) -> list[int]:
    """``--ids`` / ``--ids-file`` -> 单元 id 列表(逗号/空白/换行都能分)。"""
    raw: list[str] = []
    if args.ids:
        raw.extend(args.ids.replace("\n", ",").split(","))
    if args.ids_file:
        try:
            with open(args.ids_file, "r", encoding="utf-8") as fh:
                for line in fh:
                    raw.extend(line.replace("\n", ",").split(","))
        except OSError as exc:
            print(f"读不到 --ids-file: {exc}", file=sys.stderr)
            return []
    ids: list[int] = []
    for token in raw:
        for chunk in token.split():
            if chunk.isdigit():
                ids.append(int(chunk))
    return list(dict.fromkeys(ids))


def _short_name(name: str, limit: int = 30) -> str:
    """日志里的资产名: 只留 basename 并截断, 免得一行被 80 字符的文件名撑爆。"""
    base = os.path.basename(name or "")
    return base if len(base) <= limit else base[: limit - 1] + "…"


def _cmd_caption(args: argparse.Namespace, cfg: Config) -> int:
    """给缺描述的单元增量补语义(可中断续跑: 每条写完就入库)。

    视频按时间取帧、图片直接读文件; 音频的描述由 DSP/CLAP 模板生成, 不在此处理。

    ``--redo`` 重跑已有机器描述(换 prompt/词表后重建), 用 ``replace_tags_by_source``
    整体替换 ``vlm`` 标签 —— 只 add 不删会让新旧两套情绪标签并存, 分布反而更糟。
    ``--frames 3`` 让同一单元取 20%/50%/80% 三帧多数投票(证据落 unit_tags)。
    ``--no-write`` 只读库(不迁移、不写回), 实验阶段用: 结果只能通过 ``--dump`` 拿到。
    """
    import cv2

    from . import caption as captionmod
    from .pipeline import _fmt_duration, _vlm_hits
    from .models import MediaUnit

    if args.frames:
        want = max(1, int(args.frames))
        cfg.caption.max_frames = want
        log.info(
            "抽帧数 = %d (%s)", want,
            "20%%/50%%/80%% 三帧多数投票" if want > 1 else "取中点单帧",
        )
    no_write = bool(args.no_write)
    db_file = dbmod.db_path(cfg)
    if not os.path.exists(db_file):
        print(f"库文件不存在: {db_file}", file=sys.stderr)
        return 1

    if args.ids_file and not os.path.exists(args.ids_file):
        print(f"读不到 --ids-file: {args.ids_file}", file=sys.stderr)
        return 1
    ids = _caption_ids(args)
    if args.ids_file and not ids:
        print(f"--ids-file 没解析出任何单元 id: {args.ids_file}", file=sys.stderr)
        return 1

    # 候选池用只读连接取: --no-write 时连 schema 迁移都不做, 全程不碰生产库。
    asset_id = None
    if args.inputs:
        asset_id = dbmod.readonly_resolve_asset(db_file, args.inputs[0])
        if asset_id is None:
            print(f"未找到资产: {args.inputs[0]}", file=sys.stderr)
            return 1
    rows = dbmod.readonly_caption_pool(
        db_file, redo=bool(args.redo), ids=ids or None,
        asset_id=asset_id, limit=args.limit or 0,
    )
    rows = [r for r in rows if r.get("asset_kind") != KIND_AUDIO]
    if args.sample and args.sample < len(rows):
        # 固定种子: 同一份候选池抽到的永远是同一批, 便于前后对比 prompt 改动
        picked = random.Random(0).sample(rows, int(args.sample))
        rows = sorted(picked, key=lambda r: (r["asset_id"], r["idx"]))
    if not rows:
        print("没有需要重跑描述的单元" if args.redo else "没有需要补描述的单元")
        return 0

    dump_fh = None
    if args.dump:
        dump_dir = os.path.dirname(os.path.abspath(args.dump))
        os.makedirs(dump_dir, exist_ok=True)
        dump_fh = open(args.dump, "w", encoding="utf-8")

    # 按资产分组: 日志要能回答"这批跑的是什么影片", 而不是只给一个单元数
    asset_units: dict[int, int] = {}       # asset_id -> 本例要跑的单元数
    asset_name: dict[int, str] = {}
    for r in rows:
        aid = int(r["asset_id"])
        asset_units[aid] = asset_units.get(aid, 0) + 1
        asset_name.setdefault(aid, str(r.get("asset_name") or ""))
    asset_order = list(asset_units)        # rows 按 asset_id 排序, dict 保持首次出现顺序
    asset_pos = {aid: i + 1 for i, aid in enumerate(asset_order)}
    # 每个资产在本批里的起始序号(1 基): 进度行用它算"本片跑到第几个单元"
    asset_start: dict[int, int] = {}
    for i, r in enumerate(rows, 1):
        asset_start.setdefault(int(r["asset_id"]), i)
    preview = " → ".join(_short_name(asset_name[a]) for a in asset_order[:3])
    if len(asset_order) > 3:
        preview += f" … 共 {len(asset_order)} 个资产"
    log.info(
        "%s: %d 个单元 / %d 个资产 (prompt=%s, max_tokens=%d, frames=%d%s)",
        "重跑描述" if args.redo else "待补描述", len(rows), len(asset_order),
        "内置" if not cfg.caption.prompt else "配置覆盖", cfg.caption.max_tokens,
        cfg.caption.max_frames,
        ", 不写库" if no_write else "",
    )
    log.info("资产顺序: %s", preview)
    if no_write:
        log.info("--no-write: 只读库 + 不写标注, 结果仅经 --dump 输出")

    db = None if no_write else dbmod.Database(db_file)
    try:
        model_pack = captionmod.load_model(cfg.caption)
        if model_pack is None:
            print("语义模型不可用, 先用 analyze 确认 mlx-vlm 可加载", file=sys.stderr)
            return 1

        started = time.time()
        done = skipped = truncated = failed = dropped = 0
        cap = None
        current: Optional[int] = None
        try:
            for n, row in enumerate(rows, 1):
                try:
                    if row.get("asset_kind") == KIND_IMAGE:
                        res = captionmod.describe_image(
                            row["asset_path"], model_pack, cfg.caption
                        )
                    else:
                        if row["asset_id"] != current:
                            if cap is not None:
                                cap.release()
                            cap = cv2.VideoCapture(row["asset_path"])
                            current = int(row["asset_id"])
                            aid = int(row["asset_id"])
                            log.info(
                                "开始资产 %d/%d: %s (%d 个单元)",
                                asset_pos.get(aid, 0), len(asset_order),
                                asset_name.get(aid, ""), asset_units.get(aid, 0),
                            )
                            if not cap.isOpened():
                                log.error("打不开视频(本视频的单元全部跳过): %s", row["asset_path"])
                        if cap is None or not cap.isOpened():
                            skipped += 1
                            continue
                        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                        unit = MediaUnit(
                            index=int(row["idx"]), start_time=row["start_time"],
                            end_time=row["end_time"],
                        )
                        res = captionmod.scene_description(
                            cap, unit, fps, model_pack, cfg.caption
                        )
                except Exception as exc:  # noqa: BLE001 - 一条坏数据不该毁掉几小时的活
                    failed += 1
                    res = None
                    log.error("单元 %s 处理失败(跳过): %s", row.get("id"), exc)

                if res is not None:
                    if res.truncated:
                        truncated += 1
                    if not res.description:
                        # 截断/退化已在 caption 层当场重试过, 到这里说明重试也没救:
                        # 不入库, 留空让下次增量自动补(写坏文本反而污染检索)。
                        if res.truncated:
                            dropped += 1
                            # --redo 时旧值若是同一类脏数据(复读/刷屏), 必须清掉:
                            # 留着会让该单元永远进不了增量补描述的范围。
                            old_desc = row.get("description") or ""
                            if (
                                db is not None
                                and captionmod._is_degenerate(old_desc)
                                and db.clear_unit_description(int(row["id"]))
                            ):
                                db.replace_tags_by_source(int(row["id"]), "vlm", [])
                                log.warning(
                                    "单元 %s 的旧描述是退化输出, 已清除, 下次增量重补",
                                    row["id"],
                                )
                        else:
                            skipped += 1
                    else:
                        if db is not None:
                            db.update_unit_description(
                                int(row["id"]), res.description,
                                source="vlm", model=cfg.caption.model,
                            )
                            # 双轴坐标与描述同一批写入; None 不清旧值(见 db 层注释)
                            db.update_unit_emotion(
                                int(row["id"]), res.valence, res.arousal,
                                model=cfg.caption.model,
                                version=captionmod.model_version(),
                            )
                            # 整体替换 vlm 标签: 只 add 会让旧词表(孤独/紧张/神秘)残留,
                            # 新旧并存会让分布更集中, 等于白跑。
                            db.replace_tags_by_source(
                                int(row["id"]), "vlm", _vlm_hits(res, cfg),
                                model_name=cfg.caption.model,
                                model_version=captionmod.model_version(),
                                sync=True,
                            )
                        done += 1
                    if dump_fh is not None:
                        dump_fh.write(json.dumps({
                            "unit_id": int(row["id"]),
                            "asset_id": int(row["asset_id"]),
                            "asset": row.get("asset_name"),
                            "idx": int(row["idx"]),
                            "start": row["start_time"],
                            "end": row["end_time"],
                            "model": cfg.caption.model,
                            "image_size": cfg.caption.image_size,
                            "frames": cfg.caption.max_frames,
                            "truncated": res.truncated,
                            "raw": res.raw,
                            "parsed": res.to_dict(),
                            # 情绪双轴 + 多帧证据: 盲评/汇总脚本直接读这几项
                            "emotion": {
                                "valence": res.valence,
                                "arousal": res.arousal,
                                "frame_count": res.frame_count,
                                "support": res.support,
                            },
                        }, ensure_ascii=False) + "\n")
                        dump_fh.flush()
                if n % 10 == 0 or n == len(rows):
                    if db is not None:
                        db.commit()
                    elapsed = time.time() - started
                    eta = elapsed / n * (len(rows) - n)
                    aid = int(row["asset_id"])
                    # 只有一个资产时不再重复报一遍同样的数字
                    ctx = ""
                    if len(asset_order) > 1:
                        ctx = (
                            f" · {_short_name(asset_name.get(aid, ''))} "
                            f"{n - asset_start.get(aid, 1) + 1}/{asset_units.get(aid, 0)}"
                        )
                    log.info(
                        "%s %d/%d (%.0f%%)%s · 已用 %s, 预计还需 %s%s",
                        "重跑描述" if args.redo else "补描述",
                        n, len(rows), 100.0 * n / len(rows), ctx,
                        _fmt_duration(elapsed), _fmt_duration(eta),
                        "".join([
                            f", 截断未入库 {dropped}" if dropped else "",
                            f", 失败 {failed}" if failed else "",
                        ]),
                    )
        except KeyboardInterrupt:
            log.warning("已中断; 已完成的描述都已入库, 再次运行会从中断处继续")
        finally:
            if cap is not None:
                cap.release()
            if db is not None:
                db.commit()
            if dump_fh is not None:
                dump_fh.close()
        print(
            f"{'重跑' if args.redo else '补'}描述完成: 更新 {done} 个, "
            f"跳过 {skipped} 个, 失败 {failed} 个, "
            f"截断 {truncated} 个(重试后仍未入库 {dropped} 个, 下次增量会再补)"
            f"{'' if not no_write else '; --no-write 未写库'}"
        )
        return 0
    finally:
        if db is not None:
            db.close()


def _cmd_caption_ab(args: argparse.Namespace, cfg: Config) -> int:
    """caption 提示词 A/B 实验(只读库; 产物写 ``--out`` 目录)。"""
    from . import caption_ab

    out_dir = args.out or os.path.join("docs", "reports", "caption-ab")
    if args.from_raw:
        try:
            result = caption_ab.resummarize(args.from_raw, out_dir=out_dir, seed=args.seed)
        except (OSError, RuntimeError) as exc:
            print(f"重算失败: {exc}", file=sys.stderr)
            return 1
        print(
            f"已按当前解析器重算: {result['records']} 条记录, "
            f"配对 {result['paired_units']} 个单元(未重跑推理)"
        )
        print(f"  报告: {result['summary']}")
        print(f"  盲评: {result['blind_review']}")
        return 0

    if args.score:
        if not args.key:
            print("--score 需要同时给 --key(盲评映射表, blind-key.csv)", file=sys.stderr)
            return 1
        path = caption_ab.score_report(args.score, args.key, out_dir=out_dir)
        print(f"打分汇总已写出: {path}")
        return 0

    variants = tuple(v.strip() for v in (args.variants or "").split(",") if v.strip())
    try:
        result = caption_ab.run(
            cfg,
            limit=args.limit or 200,
            seed=args.seed,
            variants=variants or None,
            out_dir=out_dir,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"A/B 实验失败: {exc}", file=sys.stderr)
        return 1
    print(
        f"A/B 完成: {result['records']} 次推理, 配对单元 {result['paired_units']}"
    )
    print(f"  报告: {result['summary']}")
    print(f"  盲评: {result['blind_review']}")
    print(f"  映射: {result['blind_key']}(打分的人不要看)")
    return 0


def _cmd_tag_audit(args: argparse.Namespace, cfg: Config) -> int:
    """规则字段审计(只读): suggested_use / units.audio 的分布与交集。"""
    from . import ruletags

    path = dbmod.db_path(cfg)
    if not os.path.exists(path):
        print(f"库文件不存在: {path}", file=sys.stderr)
        return 1
    conn = dbmod.open_readonly(path)
    try:
        report = ruletags.audit(conn)
    finally:
        conn.close()
    text = ruletags.format_audit(report)
    print(text)
    out = args.out or os.path.join("docs", "reports", "tag-audit.md")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    log.info("审计报告已写出: %s", out)
    return 0


def _cmd_tag_rules(args: argparse.Namespace, cfg: Config) -> int:
    """把 suggested_use / units.audio 映射成独立维度的规则标签(默认只出计划)。

    先审计后映射: 审计的数字(尤其空镜交集)决定 ``SUGGESTED_USE_MERGE`` 该不该有内容,
    所以每次运行都先把审计打出来; 不加 ``--commit`` 时全程只读。
    """
    from . import ruletags

    path = dbmod.db_path(cfg)
    if not os.path.exists(path):
        print(f"库文件不存在: {path}", file=sys.stderr)
        return 1
    conn = dbmod.open_readonly(path)
    try:
        report = ruletags.audit(conn)
        plan = ruletags.plan(conn)
    finally:
        conn.close()

    print(ruletags.format_audit(report))
    print(f"\n计划: {plan['units']} 个视频单元")
    for key, count in sorted(plan["counts"].items(), key=lambda kv: -kv[1]):
        print(f"  {key}: {count}")
    if not args.commit:
        print("\n未写库(加 --commit 才写; 写入为幂等整体替换, source='rule')")
        return 0

    with dbmod.Database(path) as db:
        result = ruletags.apply(db, commit=True)
    print(f"\n已写入 {result['written']} 个单元的规则标签"
          f"({sum(result['counts'].values())} 条), 已重建检索索引")
    return 0


def _resolve_db_refs(cfg: Config, inputs: list[str]) -> list[str]:
    """把「库内 ref(id / 资产名)」换成真实路径, 其余原样返回。

    ``analyze`` 因此可以直接吃 ``analyze 4683`` —— 原来是独立的 ``audio-tag <id>``
    命令, 现在解析入口只保留 analyze 一个(见 README 的命令表)。
    """
    missing = [p for p in inputs if not os.path.exists(p)]
    if not missing:
        return inputs
    resolved: list[str] = []
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        for p in inputs:
            if os.path.exists(p):
                resolved.append(p)
                continue
            try:
                aid = db.resolve_asset(p)
                if aid is None and p.isdigit():
                    # list/search 输出的是单元 id, 也允许直接喂给 analyze
                    aid = db.asset_id_for_unit(int(p))
                asset = db.get_asset(aid) if aid is not None else None
            except Exception:       # 解析失败 -> 交给后面的"文件不存在"
                asset = None
            if asset and asset.get("path"):
                log.info("按库内资产解析: %s -> %s", p, asset["path"])
                resolved.append(asset["path"])
            else:
                resolved.append(p)
    return resolved


def _parse_role_sets(items: list[str]) -> list[tuple[str, str]]:
    """解析 ``--set ref=role``; 用途必须是已知 role。"""
    from . import role as rolemod

    out: list[tuple[str, str]] = []
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"--set 需要 <资产id或路径>=<用途>: {raw}")
        ref, role = raw.rsplit("=", 1)
        role = role.strip()
        if role not in rolemod.ROLE_DIRS:
            raise ValueError(
                f"未知用途 {role}; 可选: {', '.join(rolemod.ROLE_DIRS)}"
            )
        out.append((ref.strip(), role))
    return out


def _refresh_style(description: str, names: list[str]) -> str:
    """重算标签后刷新描述里的「风格：…」尾段(DSP 事实部分不动)。"""
    head = (description or "").split(" / 风格：")[0].strip()
    if not names:
        return head
    return head + " / 风格：" + "、".join(names)


def _print_uncertain(
    rows: list[tuple[dict, "rolemod.RoleVerdict", list["clapmod.LabelHit"]]]
) -> None:
    """打印待人工核对的标签: 维度 + 两个候选 + 分差 + 时长 + 文件。

    按分差升序 —— 差得越少越该先听; 差得多的往往是"两个都成立"(多标签才是正解)。
    """
    from collections import Counter

    status = Counter(h.status for _u, _v, hits in rows for h in hits)
    print(
        f"标签核对: 共 {sum(status.values())} 条 — 已确认 {status['detected']}"
        f" / 旁证确认 {status['confirmed']} / 待核对 {status['uncertain']}"
    )
    # 一组并列只列一行(取并列里分数高的那个), 否则同一处歧义会正反各出现一次
    items: list[tuple[dict, "clapmod.LabelHit"]] = []
    seen: set[tuple] = set()
    for u, _v, hits in rows:
        for h in hits:
            if h.status != "uncertain" or h.score < h.runner_up_score:
                continue
            key = (u.get("id"), h.dimension)
            if key in seen:
                continue
            seen.add(key)
            items.append((u, h))
    if not items:
        print("没有待核对的标签")
        return
    dims = Counter(h.dimension for _u, h in items)
    print("按维度: " + " / ".join(f"{k} {v}" for k, v in dims.most_common()))
    print("")
    print(f"{'维度':6s} {'候选':10s} {'分数':>6s} {'次名':10s} {'分数':>6s} {'差':>6s} {'时长':>7s} 文件")
    for u, h in sorted(items, key=lambda x: abs(x[1].score - x[1].runner_up_score)):
        print(
            f"{h.dimension:6s} {h.name:10s} {h.score:6.3f} {h.runner_up or '-':10s} "
            f"{h.runner_up_score:6.3f} {abs(h.score - h.runner_up_score):6.3f} "
            f"{float(u.get('duration') or 0):6.1f}s {str(u.get('asset_name', ''))[:40]}"
        )


def _print_label_distribution(
    rows: list[tuple[dict, "rolemod.RoleVerdict", list["clapmod.LabelHit"]]],
    dim_names: tuple[str, ...] = (),
) -> None:
    """按维度打印标签分布: 校准 ``audio.clap.dimensions`` 阈值的唯一依据。

    全空的维度 = 门槛过高或候选词不对; 每条素材都命中同名的维度 = 门槛过低。
    ``?N`` 表示其中 N 条是 ``uncertain``(前两名太近), 需要人工听。
    """
    from collections import Counter, defaultdict

    hits_per_dim: dict[str, Counter] = defaultdict(Counter)
    uncertain: Counter = Counter()
    order: list[str] = list(dim_names)
    for _u, _v, hits in rows:
        for hit in hits:
            if hit.dimension not in hits_per_dim:
                order.append(hit.dimension)
            hits_per_dim[hit.dimension][hit.name] += 1
            if hit.status == "uncertain":
                uncertain[(hit.dimension, hit.name)] += 1
    if not order:
        return
    print("")
    status = Counter(h.status for _u, _v, hits in rows for h in hits)
    print(
        f"语义标签分布(按维度; 共 {sum(status.values())} 条 — 已确认 {status['detected']}"
        f" / 旁证确认 {status['confirmed']} / 待核对 {status['uncertain']}"
        f"; 用于校准 audio.clap.dimensions 的阈值):"
    )
    for dim in order:
        counter = hits_per_dim.get(dim) or Counter()
        total = sum(counter.values())
        if not total:
            print(f"  {dim:8s}    0 条  (全空: 阈值过高或候选词不合适)")
            continue
        items: list[str] = []
        for name, n in counter.most_common(6):
            mark = f"?{uncertain[(dim, name)]}" if uncertain[(dim, name)] else ""
            items.append(f"{name} {n}{mark}")
        more = f" …(+{len(counter) - 6})" if len(counter) > 6 else ""
        print(f"  {dim:8s} {total:4d} 条  " + " / ".join(items) + more)


def _print_role_report(
    rows: list[tuple[dict, "rolemod.RoleVerdict", list["clapmod.LabelHit"]]],
    dim_names: tuple[str, ...] = (),
) -> None:
    """打印用途判定汇总 + 逐条结果(便于人工核对)。"""
    from collections import Counter

    from . import role as rolemod

    counts = Counter(v.role for _, v, _ in rows)
    review = [r for r in rows if r[1].needs_review]
    print(f"用途判定: {len(rows)} 条, 待核对 {len(review)} 条"
          f"({100.0 * len(review) / max(1, len(rows)):.0f}%)")
    for role, n in counts.most_common():
        print(f"  {rolemod.role_label(role):6s} {n}")
    print("")
    # 时长单独一列: 判断「短音效 vs 转场」「长音效 vs 配乐」时是最直接的线索
    print(f"{'文件':46s} {'时长':>7s} {'用途':6s} {'分数':>6s} {'差距':>6s} {'第二':8s} 标签")
    for u, v, hits in rows:
        flag = "?" if v.needs_review else " "
        names = "、".join(h.name for h in hits) or "-"
        dur = float(u.get("duration") or 0.0)
        print(
            f"{str(u.get('asset_name', ''))[:44]:44s}{flag} "
            f"{dur:6.1f}s {rolemod.role_label(v.role):6s} "
            f"{v.score:6.3f} {v.margin:6.3f} "
            f"{rolemod.role_label(v.second):8s} {names}"
        )
    _print_label_distribution(rows, dim_names)


def _cmd_ocr_facts(args: argparse.Namespace, cfg: Config) -> int:
    """给老库补画面文字事实并重判, 断点续跑。

    有逐帧行框(``units.ocr_frames``)的单元只重判(零 OCR、毫秒级), 缺行框的才抽帧
    OCR; ``screen.version`` 变了会让旧结论自动过期, 同一命令即可全库重判。
    只写事实/判定列, 不改描述/标签; 生成侧(genVideo)读这些列就不再现场抽帧。
    ``--force`` 连已有行框也重新抽帧(换了采样帧数/OCR 分辨率时用); ``-j N`` 按资产并行。
    """
    from . import backfill as backfillmod

    asset_id = None
    if args.inputs:
        with dbmod.Database(dbmod.db_path(cfg)) as db:
            asset_id = db.resolve_asset(args.inputs[0])
        if asset_id is None:
            print(f"未找到资产: {args.inputs[0]}", file=sys.stderr)
            return 1
    backfillmod.run(
        cfg,
        asset_id=asset_id,
        limit=args.limit or 0,
        force=bool(args.force),
        # 0 = 用 screen.backfill_jobs: 并发是回填自己的参数, 别跟 analyze 的 jobs 混在一个数上
        jobs=int(args.jobs or 0),
    )
    return 0


def _cmd_retag(args: argparse.Namespace, cfg: Config) -> int:
    """**从库内向量重算**音频标签与用途(不重新解析文件)。

    与 ``analyze`` 的分工: analyze 是"从源文件重新解析"(DSP + 语义 + 向量 + 入库);
    retag 只重跑"向量 → 标签/用途/描述"这一段, 短素材连原文件都不需要,
    换词库/调阈值/核对 uncertain 时用它, 比全量重解析快一个量级。

    判定不依赖文件名; 阈值/提示词都在 ``config.yaml`` 的 ``audio.role``。
    带 ``--set`` 时只做人工指定(不加载模型), 其余情况跑全量重算。
    """
    import numpy as np

    from . import clap as clapmod
    from . import evidence as evidencemod
    from . import role as rolemod
    from .models import TagHit

    try:
        sets = _parse_role_sets(args.set or [])
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    min_score = cfg.audio.role.min_score if args.min_score is None else args.min_score
    min_margin = cfg.audio.role.min_margin if args.min_margin is None else args.min_margin

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        if sets:
            for ref, role in sets:
                aid = db.resolve_asset(ref)
                if aid is None:
                    print(f"未找到资产: {ref}", file=sys.stderr)
                    continue
                units = [u for u in db.audio_units() if int(u["asset_id"]) == int(aid)]
                if not units:
                    print(f"不是音频资产: {ref}", file=sys.stderr)
                    continue
                for u in units:
                    uid = int(u["id"])
                    db.set_unit_role(
                        uid, role, source="user", commit=False, overwrite_user=True,
                    )
                    db.set_unit_audio_class(
                        uid,
                        rolemod.ROLE_AUDIO_CLASS.get(role, "unknown"),
                        rolemod.ROLE_USE.get(role, ""),
                        commit=False,
                    )
                print(f"人工指定: {ref} -> {rolemod.role_label(role)}")
            db.commit()
            return 0

        units = db.audio_units()
        if not units:
            print("库里没有音频单元")
            return 0
        if not cfg.audio.role.enabled:
            print("用途判定已关闭(audio.role.enabled: false)", file=sys.stderr)
            return 1
        pack = clapmod.load_model(cfg.audio.clap)
        if pack is None:
            print("CLAP 不可用(依赖缺失或配置关闭), 无法判定用途", file=sys.stderr)
            return 1
        emb_key = embedding_key(cfg.audio.clap)
        embs = {
            uid: np.frombuffer(blob, dtype=np.float32)
            for uid, _dim, blob in db.iter_embeddings(emb_key)
        }
        if not embs and not args.refresh_embeddings:
            # 换过窗口策略(口径键变了)就会走到这里: 不能拿"没有向量"去覆盖已有标签,
            # 否则一次误跑会把全库 clap 标签清空
            print(
                f"库里没有口径 {emb_key} 的音频向量(换过窗口策略?): "
                "先跑 `retag --refresh-embeddings`",
                file=sys.stderr,
            )
            return 1
        texts, owners = rolemod.flatten_prompts(cfg.audio.role.prompts)
        feats = clapmod.encode_texts(pack, texts)
        version = clapmod.model_version()
        dim_names = tuple(d.name for d in pack.dims)
        refreshed = 0

        rows: list[tuple[dict, rolemod.RoleVerdict, list[clapmod.LabelHit]]] = []
        skipped_user = 0
        for u in units:
            uid = int(u["id"])
            stored = embs.get(uid)
            # 常规重算也走裁决: 实测淡入/淡出/静音先否掉不成立的结构候选,
            # 分差太小的命中再由措辞一致性与多窗口投票确认(与 analyze 路径同一套规则)
            block = None
            if cfg.audio.clap.dsp_veto:
                block = evidencemod.structure_blocker(
                    evidencemod.StructureFacts.from_row(u)
                )
            if stored is None and not args.refresh_embeddings:
                vec, hits = None, []
            else:
                # 短素材用库里向量(不重解码), 长素材逐窗编码以取得投票证据;
                # --refresh-embeddings 时强制全部重编码。
                hits, vec = clapmod.tag_unit(
                    u["asset_path"], float(u["start_time"] or 0.0),
                    float(u["end_time"] or 0.0), pack, cfg.audio.clap, block,
                    None if args.refresh_embeddings else stored,
                )
            if vec is not None and vec is not stored:
                refreshed += 1
                if (cfg.audio.clap.store_embeddings
                        and not (args.dry_run or args.review)):
                    db.upsert_embedding(
                        uid, emb_key, version, int(vec.size),
                        vec.astype(np.float32).tobytes(),
                    )
            verdict = rolemod.classify(
                vec, feats, owners, min_score=min_score, min_margin=min_margin
            )
            rows.append((u, verdict, hits))
            if args.dry_run or args.review:
                continue
            db.replace_tags_by_source(
                uid, "clap",
                [
                    TagHit(name=h.name, source="clap", score=h.score,
                           model_name=cfg.audio.clap.model, model_version=version,
                           category=h.dimension, status=h.status)
                    for h in hits
                ],
                model_name=cfg.audio.clap.model, model_version=version,
            )
            names = [h.name for h in hits]
            db.update_unit_description(
                uid, _refresh_style(u["description"] or "", names),
                source=("clap" if names else "dsp"),
                model=(cfg.audio.clap.model if names else "dsp"),
            )
            if (u.get("role_source") or "") == "user":
                skipped_user += 1
                continue
            db.set_unit_role(
                uid, verdict.role, verdict.score, verdict.margin,
                verdict.second, verdict.scores, source="clap", commit=False,
            )
            db.set_unit_audio_class(
                uid,
                rolemod.ROLE_AUDIO_CLASS.get(verdict.role, "unknown"),
                rolemod.suggested_use(verdict),
                commit=False,
            )
        if not (args.dry_run or args.review):
            db.commit()
        if args.review:
            _print_uncertain(rows)
            print("\n(review: 未写库)")
            return 0
        _print_role_report(rows, dim_names)

    if args.dry_run:
        print("\n(dry-run: 未写库)")
    elif skipped_user:
        print(f"保留人工指定 {skipped_user} 条(role_source=user)")
    if refreshed:
        print(f"按当前窗口口径重算音频向量 {refreshed} 条(口径键 {emb_key})")
    return 0


def _cmd_catalog(args: argparse.Namespace, cfg: Config) -> int:
    """导出全库音频素材清单(下游编排系统的唯一入口)。"""
    from . import catalog as catalogmod

    fmt = args.format or "json"     # 清单的契约是 JSON(带 schema), csv 只做人看的一览
    out_path = args.out or os.path.join(cfg.output.dir, f"catalog.{fmt}")
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        rows = catalogmod.build_rows(db, role=args.role)
        if not rows:
            print("库里没有音频单元(先 analyze 入库)")
            return 0
        from . import organize as orgmod

        root = orgmod.infer_root([r.get("path") or "" for r in rows])
        catalogmod.write(rows, out_path, fmt, root=root)
    print(f"已导出 {catalogmod.summarize(rows)} -> {out_path}")
    return 0


def _cmd_audio_embed(args: argparse.Namespace, cfg: Config) -> int:
    """导出 CLAP 音频向量 + 标签 + 模型版本(下游不装模型也能做音文匹配)。

    只搬已入库的向量, 不加载模型、不解码音频; 输出 ``.npz`` + 同名 ``.json``。
    """
    from . import embedding as embmod

    model = embedding_key(cfg.audio.clap)
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        bundle = embmod.build_bundle(db, model)
    if not bundle.count:
        print(
            f"库里没有口径 {model} 的音频向量: 先跑 "
            "`retag --refresh-embeddings` 重算(或 analyze), 并确认 "
            "audio.clap.store_embeddings: true",
            file=sys.stderr,
        )
        return 1
    out_path = args.out or os.path.join(cfg.output.dir, "audio-embeddings.npz")
    npz_path, manifest_path = embmod.write_bundle(bundle, out_path)
    print(f"已导出 {embmod.summarize(bundle)} -> {npz_path}")
    print(f"说明书(模型/版本/逐条元信息): {manifest_path}")
    for item in bundle.skipped[:5]:
        print(f"  跳过 unit {item['unit_id']}: {item['reason']}", file=sys.stderr)
    return 0


def _cmd_audio_encode(args: argparse.Namespace, cfg: Config) -> int:
    """用同一个 CLAP 的文本塔编码文本(下游的故事段落), 输出 JSON 向量。

    下游拿这份向量和 ``audio-embed`` 的音频向量直接点积即可, 无需安装 CLAP。
    """
    from . import clap as clapmod
    from . import embedding as embmod

    texts = [t.strip() for t in (args.text or []) if t and t.strip()]
    if args.texts_file:
        try:
            with open(args.texts_file, "r", encoding="utf-8") as fh:
                texts.extend(line.strip() for line in fh if line.strip())
        except OSError as exc:
            print(f"读取文本文件失败: {exc}", file=sys.stderr)
            return 1
    if not texts:
        print(
            "用法: semantic-vault audio-encode --text 文本 [...] "
            "或 --texts-file 文件 [--out 路径]",
            file=sys.stderr,
        )
        return 1
    if not cfg.audio.clap.enabled:
        print("CLAP 已在配置中关闭(audio.clap.enabled: false)", file=sys.stderr)
        return 1
    pack = clapmod.load_model(cfg.audio.clap)
    if pack is None:
        print(
            'CLAP 不可用: 需要 pip install -e ".[audio]"(与生成音频向量时同一模型)',
            file=sys.stderr,
        )
        return 1
    try:
        vectors = clapmod.encode_texts(pack, texts)
    except Exception as exc:            # 依赖/设备异常
        print(f"文本编码失败: {exc}", file=sys.stderr)
        return 1
    payload = embmod.text_payload(
        texts, vectors, embedding_key(cfg.audio.clap), clapmod.model_version()
    )
    if args.out:
        directory = os.path.dirname(os.path.abspath(args.out))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        print(f"已编码 {len(texts)} 条 -> {args.out}")
    else:
        print(json.dumps(payload, ensure_ascii=False))
    return 0


def _cmd_organize(args: argparse.Namespace, cfg: Config) -> int:
    """按用途把音频源文件整理到子目录(默认只出计划, --apply 才移动)。"""
    from . import organize as orgmod

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        if args.rollback:
            ok, bad = orgmod.rollback(args.rollback, db)
            print(f"还原完成: 成功 {ok} 条, 失败 {bad} 条")
            return 1 if bad else 0
        try:
            plan_obj = orgmod.plan(db, cfg, root=args.root)
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            return 1
        print(orgmod.describe(plan_obj))
        for entry in plan_obj.entries:
            mark = {"planned": "  ", "skipped": "==", "moved": "->"}.get(entry.status, "??")
            rel_old = os.path.relpath(entry.old_path, plan_obj.root)
            rel_new = os.path.relpath(entry.new_path, plan_obj.root)
            extra = f"  ({entry.reason})" if entry.reason else ""
            print(f"{mark} {entry.status:7s} {rel_old} -> {rel_new}{extra}")
        if not args.apply:
            print("\n(dry-run: 未移动任何文件; 确认后加 --apply 执行)")
            return 0
        # 移动不可逆: 先备份数据库(文件本身可 rename 还原, 库回滚靠 manifest)
        if os.path.exists(db.path):
            backup = f"{db.path}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
            shutil.copy2(db.path, backup)
            print(f"数据库已备份: {backup}")
        manifest = orgmod.default_manifest_path(cfg, plan_obj.root)
        orgmod.apply(plan_obj, db, manifest)
        counts = plan_obj.counts()
        print("\n完成: " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        print(f"manifest: {manifest}")
        print(f"回滚: semantic-vault organize --rollback {manifest}")
    failed = plan_obj.counts().get("failed", 0)
    return 1 if failed else 0


def _cmd_thumbs(args: argparse.Namespace, cfg: Config) -> int:
    from . import gallery as gallerymod

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        asset_id = None
        if args.inputs:
            asset_id = db.resolve_asset(args.inputs[0])
            if asset_id is None:
                print(f"未找到资产: {args.inputs[0]}", file=sys.stderr)
                return 1
        made = gallerymod.generate_thumbnails(db, cfg, asset_id=asset_id, force=args.force)
    print(f"已生成 {made} 张缩略图 -> {gallerymod.thumb_dir(cfg)}")
    return 0


def _cmd_gallery(args: argparse.Namespace, cfg: Config) -> int:
    from . import gallery as gallerymod

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        path = gallerymod.build_gallery(db, cfg, out_path=args.out)
    print(f"素材页已生成: {path}")
    return 0


def _cmd_label(args: argparse.Namespace, cfg: Config) -> int:
    from . import events as eventsmod

    if len(args.inputs) < 2:
        print(
            "用法: semantic-vault label <事件 id> <detected|needs_review|confirmed|rejected> "
            "[--note 说明]",
            file=sys.stderr,
        )
        return 1
    try:
        event_id = int(args.inputs[0])
    except ValueError:
        print(f"事件 id 必须是整数: {args.inputs[0]}", file=sys.stderr)
        return 1
    status = args.inputs[1]
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        event = eventsmod.set_status(db, event_id, status, args.note or "")
    if event is None:
        print(f"未找到事件: {event_id}", file=sys.stderr)
        return 1
    print(f"事件 {event_id} -> {event['status']}(人工判定, 重跑扫描不会覆盖)")
    return 0


def _cmd_delete(args: argparse.Namespace, cfg: Config) -> int:
    """删除已入库资产的记录与产物; 支持 id / 路径 / 文件名 / 目录(递归匹配)。"""
    if not args.inputs:
        print(
            "缺少参数, 用法: semantic-vault delete <资产 id | 文件路径 | 目录> "
            "[--dry-run] [--yes]",
            file=sys.stderr,
        )
        return 1

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        all_assets = db.list_assets()
        by_id = {int(a["id"]): a for a in all_assets}   # 带 unit_count, 统一形状
        targets: dict[int, dict] = {}
        for ref in args.inputs:
            matched = 0
            aid = db.resolve_asset(ref)
            if aid is not None and aid in by_id:
                targets[aid] = by_id[aid]
                matched += 1
            # 目录 / 路径前缀: 即使目录已被拔掉, 也能按记录里的路径匹配
            root = os.path.abspath(ref).rstrip(os.sep) or os.sep
            prefix = root + os.sep if root != os.sep else os.sep
            for asset in all_assets:
                path = os.path.abspath(asset["path"])
                if (path == root or path.startswith(prefix)) and asset["id"] not in targets:
                    targets[asset["id"]] = asset
                    matched += 1
            if not matched:
                print(f"未找到匹配的资产: {ref}", file=sys.stderr)

        if not targets:
            print("没有可删除的记录", file=sys.stderr)
            return 1

        rows = sorted(targets.values(), key=lambda a: a["id"])
        total_units = sum(int(a["unit_count"] or 0) for a in rows)
        print(f"将删除 {len(rows)} 个已入库资产的记录(共 {total_units} 个单元):")
        for asset in rows:
            kind = KIND_LABELS.get(asset["kind"], asset["kind"])
            print(f"  id{asset['id']:>3}  {kind}  {asset['unit_count']:>4} 单元  {asset['name']}")

        if args.dry_run:
            print("--dry-run: 未做任何删除")
            return 0

        if not args.yes:
            if not sys.stdin.isatty():
                print(
                    "检测到非交互环境; 确认无误请加 --yes 重跑(不会删除源文件)",
                    file=sys.stderr,
                )
                return 1
            answer = input("确认删除以上记录? 源文件不会被删除 [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                print("已取消")
                return 0

        files = 0
        removed = 0
        for asset in rows:
            result = db.delete_asset(int(asset["id"]))
            if result is None:
                continue
            removed += 1
            files += int(result.get("deleted_files") or 0)

    extra = f", 清理 {files} 个产物文件(缩略图/切片)" if files else ""
    print(f"已删除 {removed} 个资产记录{extra}(源文件未动)")
    return 0


def _extract_ext(cfg: Config, asset: dict) -> str:
    """导出扩展名: 视频用配置格式, 音频/图片沿用源文件后缀(避免无谓转码)。"""
    if asset["kind"] == KIND_VIDEO:
        return cfg.output.extract_format.lstrip(".")
    ext = os.path.splitext(asset["path"])[1].lstrip(".")
    return ext or ("jpg" if asset["kind"] == KIND_IMAGE else "m4a")


def _cmd_extract(args: argparse.Namespace, cfg: Config) -> int:
    ref = _require_inputs(args, "semantic-vault extract <资产 id 或路径>")
    if ref is None:
        return 1
    ffmpeg = shutil.which(cfg.output.ffmpeg)
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        asset_id = db.resolve_asset(ref)
        if asset_id is None:
            print(f"未找到资产: {ref}", file=sys.stderr)
            return 1
        asset = db.get_asset(asset_id)
        if not ffmpeg and asset["kind"] != KIND_IMAGE:
            print("未找到 ffmpeg(音频/视频切片需要)", file=sys.stderr)
            return 1
        units = db.list_units(asset_id)
        out_dir = output.output_dir(cfg, asset["name"])
        ext = _extract_ext(cfg, asset)
        for u in units:
            dst = os.path.join(out_dir, f"{cfg.output.extract_prefix}_{u['idx']:03d}.{ext}")
            unit = MediaUnit(
                index=int(u["idx"]), start_time=u["start_time"], end_time=u["end_time"]
            )
            if not output.extract_one(asset["path"], unit, dst, ffmpeg, asset["kind"]):
                continue
            db.set_clip_path(u["id"], dst)
            print(f"已导出 {dst}")
    return 0


if __name__ == "__main__":  # python -m semantic_vault.cli ...
    raise SystemExit(main())
