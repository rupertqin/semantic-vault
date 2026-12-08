"""广告检测(Release 2): 关键帧(真实 PTS) -> OCR -> 博彩线索 -> 区间聚合 -> 可选 VLM 复核。

流程要点:

- **关键帧**用 ``ffmpeg -skip_frame nokey -frame_pts 1`` 导出, 文件名里的数字就是
  真实 PTS(以流 time_base 为单位), 再乘 time_base 换算成秒 —— 不按下标推时间。
- **OCR** 走项目内 Swift Vision 工具(:mod:`semantic_video.ocr`), 无 pip 依赖。
- **候选**由博彩词表 + 网址/联系方式/邀请码模式打分; 已有 Caption 文本作为弱线索。
- **聚合**把间隔小于 ``ads.gap`` 的命中共成一个区间, 区间边界吸附到最近的镜头切点。
- **复核**只对候选区间抽 3~5 帧交给 VLM, 不逐帧推理。

本模块只产出 :class:`AdCandidate`, 是否落库由 :mod:`semantic_video.events` 决定,
因此可以「只读原型」跑一遍看命中与耗时。
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

from . import ocr as ocrmod
from .config import AdsConfig, CaptionConfig

log = logging.getLogger(__name__)

# ---- 博彩线索 ----
# 这两个词表是**全项目唯一来源**: 分析侧(screen.py)按它判 is_ad/ad_hits, 生成侧
# (genVideo)只读结论, 不再自带一份。
#
# 合并历史: 原先 genVideo 侧的切片预检另有一份 STRONG_KEYWORDS/WEAK_KEYWORDS,
# 与本表重叠又不完全一致。现已并入此处, 冲突按本表既有分类处理(地名/品牌词仍是
# 弱词, 单独出现不判广告), 并去掉互为子串的词(「免费注册」⊂「注册」、「下载app」
# ⊂「下载」、「高赔率」⊂「赔率」), 否则同一个词能凑成两个弱证据。
#
# 强词(单独出现即可判候选)
STRONG_WORDS: tuple[str, ...] = (
    "博彩", "赌博", "赌场", "百家乐", "老虎机", "六合彩", "时时彩", "体育投注",
    "真人视讯", "电子游艺", "炸金花", "捕鱼达人", "娱乐城", "澳门赌场",
    "返水", "洗码", "首存", "棋牌", "投注", "下注", "赔率", "盘口", "计划群",
    "导师带", "稳赚", "包赢", "日赚", "躺赚", "上岸", "回血", "棋牌室",
    # 并入自切片预检: 押注/彩金/爆分/免费开户 是博彩推广专用词
    "押注", "彩金", "爆分", "免费开户", "银河娱乐", "太阳城",
    "bet365", "1xbet", "casino", "sportsbook", "betting", "jackpot",
    "free spins", "live dealer", "baccarat", "roulette", "slot machine",
)
# 弱词(单独出现不足以判候选, 只加分)。地名/品牌词单独出现很可能是正常内容
# (纪录片里的「葡京」「澳门」), 因此只作弱证据
WEAK_WORDS: tuple[str, ...] = (
    "彩票", "充值", "提现", "邀请码", "优惠", "代理", "注册", "扫码",
    "二维码", "下载", "澳门", "拉斯维加斯", "葡京", "威尼斯人", "赌", "庄家",
    "闲家", "筹码", "奖金", "试玩", "直播", "福利", "教程", "计划", "带单", "跟单",
    # 并入自切片预检(去掉与上面互为子串的「立即下载」「下载app」「免费注册」)
    "立即访问", "首充", "领取", "官网", "网址", "点击", "导师", "包赔",
)

_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("url", re.compile(r"(?:https?://|www\.)[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+"), 1.0),
    ("domain", re.compile(r"\b[a-z0-9][a-z0-9\-]{1,62}\.(?:com|net|cc|vip|xyz|top|app|cn|io|me|bet)\b", re.I), 0.8),
    ("phone", re.compile(r"(?:\+\d{1,3}[\s-]?)?1[3-9]\d{9}\b|\+\d{1,3}[\s-]?\d[\d\s-]{7,14}\d"), 0.6),
    ("contact", re.compile(r"(?:tg|telegram|whatsapp|wechat|微信|薇信|vx|qq|line)\s*[:：]?\s*[@A-Za-z0-9_\-]{3,}", re.I), 0.9),
    ("invite", re.compile(r"(?:邀请码|推荐码|优惠码|代理码)\s*[:：]?\s*[A-Za-z0-9]{4,}"), 0.8),
)

@dataclass
class FrameHit:
    """单帧命中。"""

    t: float
    path: str
    text: str
    keywords: list[str] = field(default_factory=list)
    score: float = 0.0


@dataclass
class Evidence:
    t: float
    source: str          # ocr | caption | vlm
    text: str
    score: float = 0.0
    frame_path: str = ""


@dataclass
class AdCandidate:
    """一个候选广告区间(尚未落库)。"""

    start: float
    end: float
    confidence: float = 0.0
    subtype: str = "gambling"
    score: float = 0.0
    keywords: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    status: str = "detected"
    model: str = ""
    review: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class ScanResult:
    candidates: list[AdCandidate] = field(default_factory=list)
    frames: int = 0
    hits: int = 0
    ocr_failures: int = 0
    seconds: float = 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "frames": self.frames,
            "hits": self.hits,
            "candidates": len(self.candidates),
            "ocr_failures": self.ocr_failures,
            "seconds": round(self.seconds, 2),
        }


# ---- 文本打分 ----

def match_text(text: str, extra: Sequence[str] = ()) -> tuple[list[str], float]:
    """返回命中线索与分数(强词 1.0 / 弱词 0.4 / 模式 0.6~1.0)。"""
    if not text:
        return [], 0.0
    lowered = text.lower()
    matched: list[str] = []
    score = 0.0
    for word in (*STRONG_WORDS, *extra):
        if word and word.lower() in lowered:
            matched.append(word)
            score += 1.0
    for word in WEAK_WORDS:
        if word.lower() in lowered:
            matched.append(word)
            score += 0.4
    for name, pattern, weight in _PATTERNS:
        found = pattern.search(text)
        if found:
            matched.append(f"{name}:{found.group(0)[:40]}")
            score += weight
    return list(dict.fromkeys(matched)), score


def caption_clues(descriptions: Iterable[tuple[float, str]], extra: Sequence[str] = ()) -> list[FrameHit]:
    """已有 Caption 描述里的广告线索(弱证据, 单独不足以成事件)。"""
    hits: list[FrameHit] = []
    for t, text in descriptions:
        matched, score = match_text(text or "", extra)
        if score > 0:
            hits.append(FrameHit(t=t, path="", text=f"[caption] {text}", keywords=matched, score=score * 0.5))
    return hits


# ---- 关键帧与 PTS ----

def _ffprobe_meta(path: str, ffprobe: str) -> dict[str, Any]:
    cmd = [
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=time_base,avg_frame_rate,r_frame_rate,duration",
        "-show_entries", "format=duration",
        "-of", "json", path,
    ]
    meta: dict[str, Any] = {}
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        data = json.loads(proc.stdout or "{}")
        stream = (data.get("streams") or [{}])[0]
        meta["time_base"] = stream.get("time_base") or ""
        meta["duration"] = float(stream.get("duration") or data.get("format", {}).get("duration") or 0.0)
        rate = (stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/1").split("/")
        num, den = float(rate[0]), float(rate[1] or 1)
        meta["fps"] = num / den if den else 0.0
    except (json.JSONDecodeError, ValueError, IndexError):
        log.warning("ffprobe 解析失败: %s", path)
    return meta


def probe_keyframe_times(path: str, ffprobe: str = "ffprobe") -> list[float]:
    """用 ffprobe 列出关键帧的真实时间戳(仅解复用, 不解码)。

    这是时间轴的**权威来源**; ``ffmpeg -frame_pts`` 生成的文件名只是帧序号
    (单位 1/fps), 不能直接当秒用, 也不能按文件名推算。
    """
    cmd = [
        ffprobe, "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey",
        "-show_entries", "frame=pts_time", "-of", "csv=p=0", path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    times: list[float] = []
    for line in (proc.stdout or "").splitlines():
        line = line.strip().strip(",")
        if not line:
            continue
        try:
            times.append(float(line))
        except ValueError:
            continue
    times.sort()
    return times


def _nearest(times: Sequence[float], target: float, tol: float = 1.0) -> Optional[float]:
    """在有序时间戳里找最接近 ``target`` 的值(超过容差返回 None)。"""
    if not times:
        return None
    lo, hi = 0, len(times) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if times[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    best = times[lo]
    for idx in (lo - 1, lo, lo + 1):
        if 0 <= idx < len(times) and abs(times[idx] - target) < abs(best - target):
            best = times[idx]
    return best if abs(best - target) <= tol else None


def extract_keyframes(
    path: str,
    out_dir: str,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    scale: int = 1280,
    limit: int = 0,
) -> list[tuple[float, str]]:
    """导出关键帧, 返回 ``[(秒, 图片路径)]``(按时间升序)。

    时间来自 ffprobe 的真实 PTS; ffmpeg 只负责出图(文件名里的数字是帧序号,
    用 ``avg_frame_rate`` 换算成近似秒后, 在真实 PTS 表里取最近值校正)。
    """
    os.makedirs(out_dir, exist_ok=True)
    meta = _ffprobe_meta(path, ffprobe)
    fps = float(meta.get("fps") or 0.0)
    true_times = probe_keyframe_times(path, ffprobe)
    step = 1
    if limit and len(true_times) > limit:
        step = int(-(-len(true_times) // int(limit)))  # ceil
    pattern = os.path.join(out_dir, "kf_%010d.jpg")
    vf = f"scale='if(gt(iw,{scale}),{scale},iw)':-2"
    if step > 1:
        vf = f"framestep={step},{vf}"
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-skip_frame", "nokey", "-i", path,
        "-vf", vf, "-fps_mode", "passthrough",
        "-frame_pts", "1", "-q:v", "3", "-f", "image2", pattern,
    ]
    started = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        log.warning("关键帧导出失败(%s): %s", path, proc.stderr.strip()[:300])
        return []

    # 容差取「关键帧间距的 60%」: 既能吸收按帧率换算的累积漂移, 又不会吸附到相邻帧
    tol = 1.0
    if len(true_times) >= 2:
        gaps = sorted(
            b - a for a, b in zip(true_times, true_times[1:]) if b > a
        )
        tol = max(0.5, min(3.0, 0.6 * gaps[len(gaps) // 2]))
    frames: list[tuple[float, str]] = []
    for name in sorted(os.listdir(out_dir)):
        m = re.match(r"kf_(\d+)\.jpg$", name)
        if not m:
            continue
        index = int(m.group(1))
        est = index / fps if fps > 0 else float(index)
        t = _nearest(true_times, est, tol=tol)
        frames.append((t if t is not None else est, os.path.join(out_dir, name)))
    frames.sort(key=lambda x: x[0])
    if limit and len(frames) > limit:
        stride = len(frames) / float(limit)
        frames = [frames[int(i * stride)] for i in range(limit)]
    log.info(
        "关键帧: %s -> %d 张 (%.1fs, 关键帧总数 %d, 抽稀步长 %d)",
        os.path.basename(path), len(frames), time.time() - started, len(true_times), step,
    )
    return frames


# ---- 区间聚合 ----

def aggregate(
    hits: Sequence[FrameHit],
    gap: float = 5.0,
    tail: float = 2.0,
    cuts: Optional[Sequence[float]] = None,
    snap: float = 3.0,
    min_duration: float = 1.0,
) -> list[AdCandidate]:
    """把命中合并成区间; 边界吸附到最近的镜头切点(``cuts``)。"""
    ordered = sorted((h for h in hits if h.score > 0), key=lambda h: h.t)
    groups: list[list[FrameHit]] = []
    for hit in ordered:
        if groups and hit.t - groups[-1][-1].t <= gap:
            groups[-1].append(hit)
        else:
            groups.append([hit])

    out: list[AdCandidate] = []
    for group in groups:
        start = group[0].t
        end = group[-1].t + tail
        if cuts:
            start = _snap(start, cuts, snap, prefer="before")
            end = _snap(end, cuts, snap, prefer="after")
        if end - start < min_duration:
            end = start + min_duration
        keywords = list(dict.fromkeys(k for h in group for k in h.keywords))
        top = max(h.score for h in group)
        confidence = min(1.0, top / 3.0 + min(0.2, 0.05 * (len(group) - 1)))
        evidence = [
            Evidence(t=h.t, source="caption" if h.path == "" else "ocr",
                     text=h.text[:800], score=h.score, frame_path=h.path)
            for h in group
        ]
        subtype = "gambling" if any(
            k.lower() in {w.lower() for w in STRONG_WORDS} for k in keywords
        ) else "unknown"
        out.append(
            AdCandidate(
                start=round(start, 3), end=round(end, 3),
                confidence=round(confidence, 3), subtype=subtype,
                score=round(sum(h.score for h in group), 3),
                keywords=keywords, evidence=evidence,
                # 单帧命中/证据偏弱的候选不直接判广告, 交给人或 VLM 复核
                status="needs_review" if confidence < 0.5 else "detected",
            )
        )
    return out


def _snap(t: float, cuts: Sequence[float], tol: float, prefer: str) -> float:
    """在 ``tol`` 秒内找最近的镜头切点; ``prefer`` 决定同距离时的取舍方向。"""
    best: Optional[float] = None
    best_d = tol
    for cut in cuts:
        d = abs(cut - t)
        if d > tol:
            continue
        if d < best_d or (
            d == best_d and best is not None and (
                (prefer == "before" and cut < best) or (prefer == "after" and cut > best)
            )
        ):
            best, best_d = cut, d
    return best if best is not None else t


# ---- 单视频扫描 ----

def scan_video(
    path: str,
    cfg: AdsConfig,
    *,
    ocr_cfg: Optional[Any] = None,
    cuts: Optional[Sequence[float]] = None,
    captions: Optional[Iterable[tuple[float, str]]] = None,
    work_dir: str = "",
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    limit: int = 0,
) -> ScanResult:
    """跑一条视频的广告扫描(只读, 不写库)。"""
    started = time.time()
    frames = extract_keyframes(
        path, work_dir or os.path.join(os.path.dirname(path) or ".", "_ads_tmp"),
        ffmpeg=ffmpeg, ffprobe=ffprobe,
        scale=cfg.keyframe_scale, limit=limit or cfg.max_keyframes,
    )
    result = ScanResult(frames=len(frames))
    if not frames:
        result.seconds = time.time() - started
        return result

    langs = list(getattr(ocr_cfg, "langs", None) or ("zh-Hans", "en-US"))
    try:
        pages = ocrmod.ocr_images([p for _, p in frames], langs=langs)
    except ocrmod.OcrUnavailable as exc:
        log.warning("OCR 不可用, 广告扫描降级为仅 Caption 线索: %s", exc)
        pages = []

    by_path = {p.path: p for p in pages}
    min_conf = float(getattr(ocr_cfg, "min_confidence", 0.0) or 0.0)
    hits: list[FrameHit] = []
    for t, img in frames:
        page = by_path.get(img)
        if page is None:
            continue
        if page.error:
            result.ocr_failures += 1
            continue
        text = "\n".join(l.text for l in page.lines if l.confidence >= min_conf)
        matched, score = match_text(text, cfg.keywords_extra)
        if score > 0:
            hits.append(FrameHit(t=t, path=img, text=text, keywords=matched, score=score))

    if captions:
        hits.extend(caption_clues(captions, cfg.keywords_extra))

    result.hits = sum(1 for h in hits if h.path)
    result.candidates = [
        c for c in aggregate(
            hits, gap=cfg.gap, tail=cfg.tail, cuts=cuts,
            snap=cfg.snap, min_duration=cfg.min_duration,
        )
        if c.score >= cfg.min_score
    ]
    # 关键帧是临时文件, 不留在证据里; 证据只保留文本(VLM 复核帧会单独持久化)
    for cand in result.candidates:
        for ev in cand.evidence:
            if ev.source == "ocr":
                ev.frame_path = ""
    result.seconds = time.time() - started
    log.info(
        "广告扫描完成: %s, 关键帧 %d, 命中帧 %d, 候选区间 %d, 耗时 %.1fs",
        os.path.basename(path), result.frames, result.hits, len(result.candidates), result.seconds,
    )
    return result


# ---- VLM 复核 ----

VLM_PROMPT = (
    "这是视频广告里的一帧。请判断画面是否在推广博彩/赌场/体育投注(赌博)类广告。"
    "只输出一行 JSON，不要解释："
    '{"ad": true/false, "type": "gambling|other", "brand": "品牌或空串", '
    '"confidence": 0~1, "reason": "简短理由"}'
)


def snapshot(path: str, t: float, dst: str, ffmpeg: str = "ffmpeg", scale: int = 960) -> bool:
    """在 ``t`` 秒截一帧(JPEG); 成功返回 True。"""
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{max(0.0, t):.3f}", "-i", path, "-frames:v", "1",
        "-vf", f"scale='if(gt(iw,{scale}),{scale},iw)':-2", "-q:v", "3", dst,
    ]
    return subprocess.run(cmd, capture_output=True).returncode == 0


def _parse_json_line(text: str) -> Optional[dict[str, Any]]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def review_candidates(
    path: str,
    candidates: Sequence[AdCandidate],
    model_pack: dict[str, Any],
    caption_cfg: CaptionConfig,
    cfg: AdsConfig,
    work_dir: str,
    ffmpeg: str = "ffmpeg",
) -> None:
    """对候选区间抽 3~5 帧做 VLM 复核, 就地更新候选的 status/confidence/review。"""
    if not candidates or not model_pack:
        return
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    model = model_pack["model"]
    processor = model_pack["processor"]
    n = max(1, int(cfg.vlm_frames))
    os.makedirs(work_dir, exist_ok=True)
    for i, cand in enumerate(candidates):
        verdicts: list[dict[str, Any]] = []
        for j in range(n):
            t = cand.start + (cand.end - cand.start) * (j + 0.5) / n
            dst = os.path.join(work_dir, f"rv_{i:03d}_{j}.jpg")
            if not snapshot(path, t, dst, ffmpeg=ffmpeg):
                continue
            try:
                prompt = apply_chat_template(
                    processor, config=model.config, prompt=VLM_PROMPT, num_images=1
                )
                out = generate(model, processor, prompt, image=dst, max_tokens=120)
                data = _parse_json_line(getattr(out, "text", "") or "")
            except Exception as exc:  # 模型侧异常不应中断整批扫描
                log.warning("VLM 复核失败 t=%.1fs: %s", t, exc)
                data = None
            if data is not None:
                data["t"] = round(t, 3)
                data["frame"] = dst
                verdicts.append(data)
            cand.evidence.append(
                Evidence(t=round(t, 3), source="vlm", text=json.dumps(data, ensure_ascii=False) if data else "",
                         score=float(data.get("confidence", 0)) if data else 0.0, frame_path=dst)
            )
        if not verdicts:
            continue
        ad_votes = [v for v in verdicts if v.get("ad") is True]
        conf = sum(float(v.get("confidence") or 0) for v in verdicts) / len(verdicts)
        cand.review = {
            "frames": len(verdicts),
            "ad_votes": len(ad_votes),
            "brand": next((str(v.get("brand")) for v in ad_votes if v.get("brand")), ""),
            "reason": next((str(v.get("reason")) for v in verdicts if v.get("reason")), ""),
        }
        cand.model = caption_cfg.model
        cand.confidence = round(min(1.0, conf), 3)
        if not ad_votes:
            cand.status = "rejected"
        elif len(ad_votes) * 2 < len(verdicts):
            cand.status = "needs_review"
        else:
            cand.status = "detected"


def find_ffmpeg(cfg_ffmpeg: str = "ffmpeg") -> tuple[str, str]:
    """返回 (ffmpeg, ffprobe) 可执行文件路径; 找不到时原样返回让调用失败可见。"""
    ffmpeg = shutil.which(cfg_ffmpeg) or cfg_ffmpeg
    ffprobe = shutil.which("ffprobe") or "ffprobe"
    return ffmpeg, ffprobe
