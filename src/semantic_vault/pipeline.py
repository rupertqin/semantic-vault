"""处理流水线: 按媒体类型分派 -> 探测 -> 分析与语义 -> 入库。

三种媒体的共性: 都登记成一个 Asset, 再切成若干 Media Unit 入库;
差异只在「怎么切」和「用什么特征/模型」。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from dataclasses import asdict
from typing import Any, Iterable, Optional

import numpy as np

from . import __version__
from . import audio as audiomod
from . import caption, clap, db as dbmod, detection, evidence, features, media, ocr, output, role as rolemod, screen, semantic, subshot, tags, textfacts
from .config import ClapConfig, Config, embedding_key
from .models import (
    KIND_AUDIO, KIND_VIDEO, MediaUnit, TagHit, UnitFeatures, UnitResult, UnitTags, tag_hits,
)

log = logging.getLogger(__name__)

_UNSET = object()   # 区分「未传模型」与「明确传 None(加载失败/不需要)」

# 每 N 个单元落一次库并写一行 checkpoint(约 2~3 分钟)。断点续跑的最小粒度;
# 太大会丢进度, 太小会让 SQLite 一直在写。
_CHECKPOINT_BATCH = 50


def _fmt_duration(seconds: float) -> str:
    total = int(round(max(0.0, seconds)))
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


# ---- 断点续跑: 每单元结果落一行 jsonl, 崩溃后按 (idx, start, end) 复用 ----

def _checkpoint_signature(cfg: Config, path: str) -> str:
    """配置指纹。检测/采样/子镜头/语义/标签/caption/音频或代码版本一变,
    checkpoint 就换文件名 —— 不会拿旧口径的结果去续跑。"""
    payload = {
        "v": __version__,
        "path": os.path.abspath(path),
        "detection": asdict(cfg.detection),
        "sampling": asdict(cfg.sampling),
        "subshot": asdict(cfg.subshot),
        "semantic": asdict(cfg.semantic),
        "tagging": asdict(cfg.tagging),
        "caption": asdict(cfg.caption),
        "audio": asdict(cfg.audio),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _checkpoint_file(cfg: Config, path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0][:40]
    return os.path.join(
        cfg.output.dir, ".analyze_state", f"{stem}-{_checkpoint_signature(cfg, path)}.jsonl"
    )


def _unit_key(idx: int, start: float, end: float) -> str:
    return f"{idx}:{start:.2f}:{end:.2f}"


def _result_to_json(r: UnitResult) -> dict[str, Any]:
    return {
        "idx": r.unit.index,
        "start": r.unit.start_time or 0.0,
        "end": r.unit.end_time or 0.0,
        "frame_start": r.unit.frame_start,
        "frame_end": r.unit.frame_end,
        "tags": asdict(r.tags),
        "features": asdict(r.features),
        "hits": [asdict(h) for h in r.hits],
        "description": r.description,
        "description_source": r.description_source,
        "description_model": r.description_model,
        "text_lines": r.text_lines,
        "ocr_frames": r.ocr_frames,
        "is_ad": r.is_ad,
        "ad_hits": r.ad_hits,
        "text_card": r.text_card,
        "text_level": r.text_level,
        "has_subtitle": r.has_subtitle,
        "subtitle_band": r.subtitle_band,
        "screen_version": r.screen_version,
    }


def _result_from_json(d: dict[str, Any], unit: MediaUnit) -> UnitResult:
    """用 checkpoint 里的结果重建 UnitResult; 单元范围以本次检测为准。"""
    return UnitResult(
        unit=unit,
        tags=UnitTags(**d.get("tags", {})),
        features=UnitFeatures(**d.get("features", {})),
        hits=[TagHit(**h) for h in d.get("hits", [])],
        description=d.get("description", ""),
        description_source=d.get("description_source", ""),
        description_model=d.get("description_model", ""),
        text_lines=int(d.get("text_lines") or 0),
        ocr_frames=d.get("ocr_frames", ""),
        is_ad=bool(d.get("is_ad")),
        ad_hits=d.get("ad_hits", ""),
        text_card=bool(d.get("text_card")),
        text_level=d.get("text_level", ""),
        has_subtitle=bool(d.get("has_subtitle")),
        subtitle_band=float(d.get("subtitle_band") or 0.0),
        screen_version=int(d.get("screen_version") or 0),
    )


def _load_checkpoint(path: str) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path or not os.path.exists(path):
        return done
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                done[_unit_key(int(d["idx"]), float(d["start"]), float(d["end"]))] = d
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.warning("checkpoint 读取失败, 当作没有: %s", exc)
        return {}
    return done


def _ensure_caption_model(cfg: Config, model_pack: Any) -> Optional[dict[str, Any]]:
    if model_pack is not _UNSET:
        return model_pack
    return caption.load_model(cfg.caption) if cfg.caption.enabled else None


def _ensure_clap_model(cfg: Config, model_pack: Any) -> Optional["clap.ClapPack"]:
    if model_pack is not _UNSET:
        return model_pack
    return clap.load_model(cfg.audio.clap) if cfg.audio.clap.enabled else None


def _vlm_hits(res: caption.CaptionResult, cfg: Config) -> list[TagHit]:
    """VLM 输出的情绪/景别/内容 -> 带来源、类别与多帧证据的标签。

    ``category`` 显式给: 词表里新增、预置字典里还没有的词, 不带类别会被 db
    归到「其他」, 之后按维度过滤就找不到它们。

    ``support_count`` / ``frame_count`` 只对**多帧**运行写(≥2 帧): 单帧运行写 1/1
    会让前端把「只看了一帧」误读成「多帧一致」, 与 NULL(无证据)无法区分。
    """
    pairs: list[tuple[str, str]] = [(m, "情绪") for m in res.mood]
    if res.shot_scale:
        pairs.append((res.shot_scale, "景别"))
    if res.content:
        pairs.append((res.content, "内容"))
    for name, category in (
        (res.crowd, "人群"), (res.era, "时代"), (res.usage, "用途"), (res.objects, "物件"),
    ):
        if name:
            pairs.append((name, category))
    version = caption.model_version()
    frames = int(res.frame_count or 0)
    hits: list[TagHit] = []
    for name, category in pairs:
        support = res.support.get(f"{category}:{name}") if frames >= 2 else None
        # 没有 support 的标签不写 frame_count: vote_scope="mood" 下景别/内容只来自
        # 「最完整那一帧」, 写 "3 帧" 会让人以为它做了多帧一致判定。
        frame_count = frames if (frames >= 2 and support is not None) else None
        # 低于半数支持才算「多帧不一致」; 一致(support == frame_count)仍是 detected,
        # confirmed 只留给人工标注 —— 模型没有校准过的概率, 不给它这个状态。
        status = "detected"
        if support is not None and frame_count and support * 2 < frame_count:
            status = "uncertain"
        hits.append(
            TagHit(
                name=name, source="vlm", category=category,
                model_name=cfg.caption.model, model_version=version,
                status=status, support_count=support, frame_count=frame_count,
            )
        )
    return hits


def _emotion_fields(
    res: Optional[caption.CaptionResult], cfg: Config
) -> dict[str, Any]:
    """``UnitResult`` 的情绪双轴四字段(ADR 0009)。

    两个坐标都缺时连模型名/版本一起不写: 只写模型名会看起来像「判过但值为空」,
    而 NULL 的含义是「没判过」, 两者不能混。
    """
    if res is None or (res.valence is None and res.arousal is None):
        return {}
    return {
        "valence": res.valence,
        "arousal": res.arousal,
        "emotion_model": cfg.caption.model,
        "emotion_version": caption.model_version(),
    }


def process_asset(
    path: str, cfg: Config, caption_model: Any = _UNSET, clap_model: Any = _UNSET,
    *, resume: bool = False,
) -> int:
    """按扩展名分派到视频/音频/图片管线, 返回 asset_id。"""
    kind = media.kind_for(path)
    if kind is None:
        raise RuntimeError(
            f"不支持的媒体类型: {path}\n"
            f"支持: 视频 {', '.join(media.VIDEO_EXTS)}; "
            f"音频 {', '.join(media.AUDIO_EXTS)}; 图片 {', '.join(media.IMAGE_EXTS)}"
        )
    if kind == KIND_VIDEO:
        return process_video(path, cfg, caption_model, resume=resume)
    if kind == KIND_AUDIO:
        return process_audio(path, cfg, clap_model)
    return process_image(path, cfg, caption_model)


# ---- 视频(镜头切片) ----

def process_video(
    path: str, cfg: Config, caption_model: Any = _UNSET, *, resume: bool = False
) -> int:
    """处理单个视频, 写入数据库, 返回 asset_id。源视频保持原位, 只读。

    每 ``_CHECKPOINT_BATCH`` 个单元落一次库并写 checkpoint; ``resume=True``
    时先读 checkpoint, 已算过的单元直接复用(不重新跑 VLM)。
    """
    t0 = time.time()
    info, cap = features.probe_video(path)
    fps = info.fps or 1.0
    log.info(
        "开始处理视频 %s(%s, %dx%d, %.2ffps)",
        os.path.basename(path), _fmt_duration(info.duration or 0.0),
        info.width, info.height, fps,
    )

    # 黑白片预检: 采样判断是否黑白, 是则检测端忽略 hue/sat 噪声(仅在未显式配置时)
    if not cfg.detection.luma_only and features.probe_grayscale(cap, cfg.sampling.bw_saturation):
        cfg.detection.luma_only = True

    # 1) 场景检测
    log.info("检测镜头边界…")
    scenes = detection.detect_scenes(path, cfg.detection)
    log.info("检测到 %d 个镜头(%.1fs)", len(scenes), time.time() - t0)
    # 1.5) 子镜头内容分割: 长镜头内部按内容变化再切分
    before = len(scenes)
    scenes = subshot.split_subshots(cap, scenes, fps, cfg.sampling, cfg.subshot)
    if len(scenes) != before:
        log.info("子镜头分割后 %d 个单元(%+d)", len(scenes), len(scenes) - before)
    for sc in scenes:  # 以 cv2 帧率为准, 重算帧号
        sc.frame_start = int(round((sc.start_time or 0.0) * fps))
        sc.frame_end = int(round((sc.end_time or 0.0) * fps))

    # 2) 音频解码(整段一次)
    audio_track = None
    if cfg.audio.enabled:
        audio_track = features.decode_audio(path, cfg.audio)
    info.has_audio = audio_track is not None
    log.info("音频: %s", "已解码" if audio_track is not None else "无/未解码")

    # 3) 逐单元: 视觉/音频特征 + 经典 CV 标签 + Qwen 语义(描述/情绪/景别/内容)
    model_pack = _ensure_caption_model(cfg, caption_model)
    results: list[UnitResult] = []
    total = len(scenes)
    step = max(1, total // 20)          # 大约每 5% 报一次进度
    ckpt_path = _checkpoint_file(cfg, path) if total else ""
    done = _load_checkpoint(ckpt_path) if (resume and ckpt_path) else {}
    if ckpt_path:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    ckpt_fh = open(ckpt_path, "a" if done else "w", encoding="utf-8") if ckpt_path else None
    pending: list[UnitResult] = []      # 还没落库的新结果
    reused = 0
    log.info(
        "开始逐单元分析: %d 个单元%s%s",
        total,
        " + 语义描述" if model_pack else "(仅 CV 标签)",
        f", 断点续跑复用 {len(done)} 个" if done else "",
    )
    try:
        with dbmod.Database(dbmod.db_path(cfg)) as db:
            asset_id = db.upsert_asset(info)
            for i, sc in enumerate(scenes, 1):
                cached = done.get(_unit_key(sc.index, sc.start_time or 0.0, sc.end_time or 0.0))
                if cached is not None:
                    results.append(_result_from_json(cached, sc))
                    reused += 1
                    continue
                t_cv = time.time()
                # 每个单元只 seek 一次: 特征与 caption 复用同一批采样帧
                samples = features.sample_scene_frames(cap, sc, fps, cfg.sampling)
                feat = features.analyze_visual(
                    cap, sc, fps, cfg.sampling, frames=[f for _, f in samples]
                )
                if audio_track is not None:
                    rms, zcr, speech, music, silence = features.scene_audio_features(
                        audio_track, sc, cfg.audio
                    )
                    feat.rms, feat.zcr = rms, zcr
                    feat.speech_ratio, feat.music_ratio, feat.silence_ratio = speech, music, silence
                # 画面文字事实 + 判定: 复用同一批采样帧(全分辨率), 只多花 OCR 时间,
                # 不再 seek。判定先于标签计算: 「文字量」维度直接用它的 text_level;
                # 没算过(ocr_frames 为空)时不产文字量标签, 也不写 screen_version。
                cls = semantic.classify(sc, feat, cfg.semantic, audio_available=info.has_audio)
                t_facts = time.time()
                facts = textfacts.analyze_frames(samples, cfg.ocr)
                verdict = screen.judge(
                    facts.ocr_frames, feat.text_score, cfg.screen, content=cls.content
                )
                facts_cost = time.time() - t_facts
                cv_tags = tags.derive_tags(  # 字幕/光线/色调/运镜/动态/文字量
                    feat,
                    cfg.tagging,
                    text_level=verdict.text_level if verdict.version else "",
                    # 字幕以逐帧行框判定为准；没判过才退回 lower_text_score
                    has_subtitle=verdict.has_subtitle if verdict.version else None,
                )
                hits = tag_hits(cv_tags, "cv")
                description = ""
                cap_res: Optional[caption.CaptionResult] = None
                cv_cost = time.time() - t_cv - facts_cost
                vlm_cost = 0.0
                if model_pack is not None:
                    t_vlm = time.time()
                    reuse = samples if cfg.caption.reuse_feature_frames else None
                    cap_res = caption.scene_description(
                        cap, sc, fps, model_pack, cfg.caption, frames=reuse
                    )
                    description = cap_res.description
                    hits.extend(_vlm_hits(cap_res, cfg))
                    vlm_cost = time.time() - t_vlm
                r = UnitResult(
                    unit=sc, tags=cls, features=feat, hits=hits,
                    description=description,
                    description_source="vlm" if description else "",
                    description_model=cfg.caption.model if description else "",
                    text_lines=facts.text_lines,
                    ocr_frames=facts.ocr_frames,
                    is_ad=verdict.is_ad,
                    ad_hits=verdict.ad_hits,
                    text_card=verdict.text_card,
                    text_level=verdict.text_level if verdict.version else "",
                    has_subtitle=verdict.has_subtitle,
                    subtitle_band=verdict.subtitle_band,
                    screen_version=verdict.version,
                    **_emotion_fields(cap_res, cfg),
                )
                results.append(r)
                pending.append(r)
                if ckpt_fh is not None:
                    ckpt_fh.write(json.dumps(_result_to_json(r), ensure_ascii=False) + "\n")
                    ckpt_fh.flush()
                if len(pending) >= _CHECKPOINT_BATCH:
                    # 只写这批, 不删还没跑到的旧单元(否则下次重跑会把它们当删除)
                    db.replace_units(asset_id, pending, prune=False)
                    pending.clear()
                log.debug(
                    "单元 %d: CV %.2fs + VLM %.2fs + 文字事实 %.2fs",
                    i, cv_cost, vlm_cost, facts_cost,
                )
                if i % step == 0 or i == total:
                    elapsed = time.time() - t0
                    eta = elapsed / i * (total - i)
                    log.info(
                        "单元 %d/%d (%.0f%%) 已用 %s, 预计还需 %s",
                        i, total, 100.0 * i / total,
                        _fmt_duration(elapsed), _fmt_duration(eta),
                    )
            if reused:
                log.info("断点续跑: 复用 %d 个单元, 本次新算 %d 个", reused, total - reused)

            # 4) 可选: 实际切片段
            if cfg.output.extract:
                log.info("切出片段…")
                output.extract_clips(path, results, cfg)

            # 5) 入库收尾: 非破坏性更新 + 删掉本次没产出的旧单元
            #    不再 renumber_ids(): 主键被事件/人工标注引用, 重排会让这些引用错位。
            log.info("写入数据库…")
            db.replace_units(asset_id, results, prune=True)
    finally:
        cap.release()
        if ckpt_fh is not None:
            ckpt_fh.close()

    if ckpt_path:
        try:
            os.remove(ckpt_path)          # 成功才删; 中断时留着给 --resume
        except OSError:
            pass

    log.info(
        "已处理 %s: %d 个单元, 耗时 %s",
        os.path.basename(path), len(results), _fmt_duration(time.time() - t0),
    )
    return asset_id


# ---- 图片(单单元, 无时间轴) ----

def _ocr_image(path: str, frame: np.ndarray, cfg: Config) -> str:
    """识别图片文字; 大图先缩到 ocr_max_side, 避免 Vision 在超大图上不稳。"""
    if not cfg.image.ocr or not cfg.ocr.enabled:
        return ""
    src = path
    tmp_path = ""
    try:
        h, w = frame.shape[:2]
        limit = max(256, int(cfg.image.ocr_max_side or 1600))
        if max(h, w) > limit:
            import cv2

            scale = limit / float(max(h, w))
            small = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as fh:
                tmp_path = fh.name
            cv2.imwrite(tmp_path, small, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            src = tmp_path
        return ocr.ocr_text([src], langs=cfg.ocr.langs)[0].strip()
    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def process_image(path: str, cfg: Config, caption_model: Any = _UNSET) -> int:
    """处理单张图片: CV 特征 + VLM 描述 + OCR 文字, 写成一个无时间轴单元。"""
    t0 = time.time()
    info = media.probe_image(path)
    frame = media.read_image(path)
    if frame is None:
        raise RuntimeError(f"读不到图片: {path}")
    log.info("开始处理图片 %s(%dx%d)", os.path.basename(path), info.width, info.height)

    feat = features.visual_features_from_frames([frame], cfg.sampling)
    feat.motion = 0.0                     # 静态画面, 便于与视频单元统一筛选
    hits = tag_hits(tags.derive_image_tags(feat, cfg.tagging), "cv")

    model_pack = _ensure_caption_model(cfg, caption_model)
    description = ""
    cap_res: Optional[caption.CaptionResult] = None
    if model_pack is not None:
        cap_res = caption.describe_image(path, model_pack, cfg.caption)
        description = cap_res.description
        hits.extend(_vlm_hits(cap_res, cfg))

    ocr_text = _ocr_image(path, frame, cfg)
    unit = MediaUnit(index=0)             # 图片没有时间轴: start/end 都是 None
    result = UnitResult(
        unit=unit, tags=UnitTags(), features=feat, hits=hits,
        description=description,
        description_source="vlm" if description else "",
        description_model=cfg.caption.model if description else "",
        ocr_text=ocr_text,
        **_emotion_fields(cap_res, cfg),
    )

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        asset_id = db.upsert_asset(info)
        db.replace_units(asset_id, [result])

    log.info(
        "已处理 %s: 1 个单元(OCR %d 字), 耗时 %s",
        os.path.basename(path), len(ocr_text), _fmt_duration(time.time() - t0),
    )
    return asset_id


# ---- 音频(整首或静音切段) ----

_AUDIO_USE = {
    "music": "背景音乐素材",
    "sfx": "音效素材",
    "speech": "人声素材",
    "ambience": "环境音素材",
}


def _audio_unit_tags(
    clap_hits: list[clap.LabelHit], clap_cfg: ClapConfig
) -> UnitTags:
    """把 CLAP 命中的类型标签映射到 ``audio`` 分类(没有命中就留 unknown)。

    ``type_labels`` 只登记「用途」维度的词(背景音乐/音效/环境音/人声/旁白);
    来源/乐器/情绪这些内容维度不参与用途判定 —— 内容与用途是两件事(ADR 0003)。
    """
    classes = {
        clap_cfg.type_labels[hit.name]
        for hit in clap_hits
        if hit.name in clap_cfg.type_labels
    }
    cls = UnitTags()
    if len(classes) == 1:
        only = next(iter(classes))
        cls.audio = only
        cls.suggested_use = _AUDIO_USE.get(only, "一般素材")
    elif classes:
        cls.audio = "mixed"
    return cls


def process_audio(path: str, cfg: Config, clap_model: Any = _UNSET) -> int:
    """处理单个音频: DSP 特征 + 可选 CLAP 标签/向量, 按配置切段(默认整首)。"""
    t0 = time.time()
    info = media.probe_audio(path)
    log.info(
        "开始处理音频 %s(%s, %s Hz, %s 声道)",
        os.path.basename(path), _fmt_duration(info.duration or 0.0),
        info.sample_rate or "?", info.channels or "?",
    )

    analysis = audiomod.analyze_file(path, cfg.audio.dsp)
    if analysis is None:
        raise RuntimeError(
            f"音频解码失败(需要 ffmpeg 且文件含音频流): {path}"
        )
    if info.duration is None:
        info.duration = analysis.duration

    ranges = audiomod.segment_ranges(analysis, cfg.audio.segmentation)
    log.info("音频切段: %d 个单元(策略 %s)", len(ranges),
             "silence" if cfg.audio.segmentation.enabled else "整首")

    model_pack = _ensure_clap_model(cfg, clap_model)
    # 用途提示词只编码一次(内容驱动, 与文件名无关; 见 role.py)
    role_feats: Optional[np.ndarray] = None
    role_owners: list[str] = []
    if model_pack is not None and cfg.audio.role.enabled:
        texts, role_owners = rolemod.flatten_prompts(cfg.audio.role.prompts)
        role_feats = clap.encode_texts(model_pack, texts)
    results: list[UnitResult] = []
    embeddings: dict[int, np.ndarray] = {}
    verdicts: dict[int, rolemod.RoleVerdict] = {}
    for i, (start, end) in enumerate(ranges):
        feat = audiomod.features_for(analysis, start, end, cfg.audio.dsp)
        hits: list[TagHit] = []
        desc_parts = [audiomod.describe(feat, end - start, info)]
        clap_hits: list[clap.LabelHit] = []
        if model_pack is not None:
            # 常规解析也走裁决: 实测淡入/淡出/静音先剔掉物理上不成立的结构候选,
            # 分差太小的命中再靠措辞一致性升为 confirmed(见 evidence.py / ADR 0006)
            block = None
            if cfg.audio.clap.dsp_veto:
                block = evidence.structure_blocker(
                    evidence.StructureFacts.from_features(feat, end - start)
                )
            clap_hits, vec = clap.analyze(
                path, start, end, model_pack, cfg.audio.clap, block=block
            )
            for hit in clap_hits:
                hits.append(TagHit(
                    name=hit.name, source="clap", score=hit.score,
                    model_name=cfg.audio.clap.model,
                    model_version=clap.model_version(),
                    # 维度名进 tags.category: 检索/报告可以按「乐器」「情绪」分组
                    category=hit.dimension, status=hit.status,
                ))
            if clap_hits:
                desc_parts.append("风格：" + "、".join(h.name for h in clap_hits))
            if vec is not None and cfg.audio.clap.store_embeddings:
                embeddings[i] = vec
            if vec is not None and role_feats is not None:
                verdicts[i] = rolemod.classify(
                    vec, role_feats, role_owners,
                    min_score=cfg.audio.role.min_score,
                    min_margin=cfg.audio.role.min_margin,
                )

        unit = MediaUnit(index=i, start_time=start, end_time=end)
        results.append(UnitResult(
            unit=unit,
            tags=_audio_unit_tags(clap_hits, cfg.audio.clap),
            features=feat,
            hits=hits,
            description=" / ".join(p for p in desc_parts if p),
            description_source=("clap" if clap_hits else "dsp"),
            description_model=cfg.audio.clap.model if clap_hits else "dsp",
            ocr_text="",
        ))

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        asset_id = db.upsert_asset(info)
        new_ids = db.replace_units(asset_id, results)
        if embeddings:
            for idx, vec in embeddings.items():
                unit_id = new_ids.get(idx)
                if unit_id is None:
                    continue
                db.upsert_embedding(
                    unit_id, embedding_key(cfg.audio.clap), clap.model_version(),
                    int(vec.size), vec.astype(np.float32).tobytes(),
                )
        for idx, verdict in verdicts.items():
            unit_id = new_ids.get(idx)
            if unit_id is None:
                continue
            db.set_unit_role(
                unit_id, verdict.role, verdict.score, verdict.margin,
                verdict.second, verdict.scores, source="clap", commit=False,
            )
            db.set_unit_audio_class(
                unit_id,
                rolemod.ROLE_AUDIO_CLASS.get(verdict.role, "unknown"),
                rolemod.suggested_use(verdict),
                commit=False,
            )
        db.commit()

    log.info(
        "已处理 %s: %d 个单元, 耗时 %s",
        os.path.basename(path), len(results), _fmt_duration(time.time() - t0),
    )
    return asset_id


def process_many(paths: Iterable[str], cfg: Config) -> list[int]:
    """批量处理; 模型只加载一次(caption / CLAP 各一次)。"""
    paths = list(paths)
    caption_model: Any = _UNSET
    clap_model: Any = _UNSET
    if cfg.caption.enabled:
        caption_model = caption.load_model(cfg.caption)
    if cfg.audio.clap.enabled:
        clap_model = clap.load_model(cfg.audio.clap)
    ids: list[int] = []
    for n, path in enumerate(paths, 1):
        if len(paths) > 1:
            log.info("===== [%d/%d] %s =====", n, len(paths), os.path.basename(path))
        ids.append(process_asset(path, cfg, caption_model, clap_model))
    return ids


# 旧名保留: 早期调用方(cli/tests)用 process_video 直接跑视频
__all__ = [
    "process_asset", "process_video", "process_audio", "process_image", "process_many",
]
