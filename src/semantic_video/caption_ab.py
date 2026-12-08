"""caption 提示词 A/B 实验(ADR 0009): 分层抽样 + 同帧三版本 + 指标报告 + 盲评表。

设计约束(与 docs/adr/0009 一致):

- **只读库**: 候选池走只读连接, 结果只落到 ``--out`` 目录; 生产库一条标注都不动。
- **同帧比较**: 每条单元只抽一次帧, 三个变体共用同一帧 —— 否则比的是画面差异,
  不是提示词差异。
- **同一预算**: ``max_tokens`` / ``image_size`` / 采样参数三版本完全一致, 这里不覆盖。
- **两套抽样**: ``production``(每个单元等概率, 单元多的长片自然占比高)与
  ``asset-balanced``(每个资产先各 1 条, 余额按单元数比例分配), 分别报告。
- **熵不等于准确率**: 自动化指标只描述分布, ``blind-review.csv`` 的人工 1~5 分
  才是结论依据(``score_report`` 汇总)。
"""
from __future__ import annotations

import csv
import json
import logging
import math
import os
import random
import time
from collections import Counter, defaultdict
from dataclasses import replace
from typing import Any, Iterable, Optional, Sequence

from . import caption as captionmod
from . import db as dbmod
from .config import (
    AROUSAL_VALUES, CAPTION_FIELDS, CAPTION_PROMPT_VARIANTS, VALENCE_VALUES, Config,
    build_caption_prompt_variant, caption_example_values,
)

log = logging.getLogger(__name__)

STRATUM_PRODUCTION = "production"
STRATUM_BALANCED = "asset-balanced"
STRATA: tuple[str, ...] = (STRATUM_PRODUCTION, STRATUM_BALANCED)

# 双轴数值 -> 中文档位(从词表反查, 不手写第二份映射)
VALENCE_NAMES: dict[float, str] = {v: k for k, v in VALENCE_VALUES.items()}
AROUSAL_NAMES: dict[float, str] = {v: k for k, v in AROUSAL_VALUES.items()}


def reuse_probes() -> tuple[tuple[str, str], ...]:
    """示例词复用率的探针 = base 示例里的取值(示例改了探针自动跟上)。"""
    base = caption_example_values("base")
    return (
        ("mood", base.get("情绪", "")),
        ("shot_scale", base.get("景别", "")),
        ("content", base.get("内容", "")),
        ("crowd", base.get("人群", "")),
    )

_CSV_FIELDS = (
    "review_id", "stratum", "unit_id", "asset", "frame_time",
    "description", "mood", "valence", "arousal", "shot_scale", "content",
    "crowd", "era", "usage", "objects", "fields_ok", "score", "note",
)


# ---------------------------------------------------------------- 抽样


def _group_by_asset(rows: Sequence[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[int(row["asset_id"])].append(row)
    for pool in groups.values():
        pool.sort(key=lambda r: int(r["idx"]))
    return dict(groups)


def production_sample(rows: Sequence[dict[str, Any]], n: int, seed: int = 0) -> list[dict[str, Any]]:
    """生产分布: 每个单元等概率抽样(单元多的长片自然出现得多)。"""
    pool = sorted(rows, key=lambda r: (int(r["asset_id"]), int(r["idx"])))
    if n >= len(pool):
        return pool
    rng = random.Random(seed * 2 + 1)
    return sorted(rng.sample(pool, int(n)), key=lambda r: (int(r["asset_id"]), int(r["idx"])))


def balanced_sample(rows: Sequence[dict[str, Any]], n: int, seed: int = 0) -> list[dict[str, Any]]:
    """资产均衡: 每个资产先各 1 条, 余额按单元数比例分配(最大余数法)。

    目的不是"公平代表每个资产"这么简单 —— 库里 60 部长片吃掉九成单元,
    纯随机抽会让实验结论只反映几部片子; 这一层保证小资产也有发言权。
    """
    groups = _group_by_asset(rows)
    assets = sorted(groups)
    total_units = sum(len(v) for v in groups.values())
    if n >= total_units:
        return sorted(rows, key=lambda r: (int(r["asset_id"]), int(r["idx"])))
    rng = random.Random(seed * 2 + 2)

    quota: dict[int, int] = {aid: 0 for aid in assets}
    for aid in rng.sample(assets, min(n, len(assets))):
        quota[aid] = 1
    remaining = n - sum(quota.values())
    if remaining > 0:
        exact = {aid: remaining * len(groups[aid]) / total_units for aid in assets}
        for aid in assets:
            quota[aid] += int(exact[aid])
        left = n - sum(quota.values())
        order = sorted(assets, key=lambda a: (-(exact[a] - int(exact[a])), a))
        for aid in order[:left]:
            quota[aid] += 1

    picked: list[dict[str, Any]] = []
    for aid in assets:
        pool = groups[aid]
        k = min(quota[aid], len(pool))
        if k:
            picked.extend(rng.sample(pool, k))
    # 配额受「资产本身单元数不足」影响时会有缺口, 从剩余单元里随机补齐
    if len(picked) < n:
        taken = {int(r["id"]) for r in picked}
        rest = [r for r in rows if int(r["id"]) not in taken]
        need = min(n - len(picked), len(rest))
        picked.extend(rng.sample(rest, need))
    return sorted(picked, key=lambda r: (int(r["asset_id"]), int(r["idx"])))


def sample_units(
    rows: Sequence[dict[str, Any]], n: int, seed: int = 0,
) -> dict[str, list[dict[str, Any]]]:
    """按层抽样: 每层各 ``n // 2`` 条(奇数时 production 多一条)。

    第二层从第一层**没抽到的**单元里抽: 两层若重叠, 「配对单元数」会小于 n,
    报告里的 200 条就成了虚数, 同一条画面还会被两套分布重复计入。
    """
    total = max(1, int(n))
    half = total // 2
    n_prod = total - half
    production = production_sample(rows, n_prod, seed)
    used = {int(r["id"]) for r in production}
    rest = [r for r in rows if int(r["id"]) not in used]
    return {
        STRATUM_PRODUCTION: production,
        STRATUM_BALANCED: balanced_sample(rest, half, seed),
    }


# ---------------------------------------------------------------- 指标(纯函数)


def entropy(counts: Iterable[int]) -> float:
    """香农熵(bit)。分布越散越大; 单值分布为 0。空输入返回 0。"""
    values = [int(c) for c in counts if c and c > 0]
    total = sum(values)
    if not values or total <= 0:
        return 0.0
    return -sum((v / total) * math.log2(v / total) for v in values)


def field_count(parsed: dict[str, Any]) -> int:
    """一条解析结果里有多少个非空字段(上限 = len(CAPTION_FIELDS) = 13)。

    描述在上层是「场景：…\\n人物：…」的多行串, 所以四行要按前缀逐个数,
    不能只算「描述非空」。
    """
    n = 0
    description = str(parsed.get("description") or "")
    for key in ("场景", "人物", "动作", "叙事"):
        if f"{key}：" in description:
            n += 1
    if parsed.get("mood"):
        n += 1
    if parsed.get("valence") is not None:
        n += 1
    if parsed.get("arousal") is not None:
        n += 1
    for key in ("shot_scale", "content", "crowd", "era", "usage", "objects"):
        if str(parsed.get(key) or "").strip():
            n += 1
    return min(n, len(CAPTION_FIELDS))


def line_complete(raw: str) -> bool:
    """模型是否把 13 行**都写出来了**(不看取值是否在词表内)。

    与 :func:`field_count` 是两个问题: 前者测「输出结构是否稳定」(示例的真实作用),
    后者测「有多少值能直接用」。模型说「物件：手机」时行是齐的, 只是值不在封闭词表,
    把它算成"缺字段"会冤枉更爱描述具体物件的变体。
    """
    text = str(raw or "")
    return all(f"{key}：" in text or f"{key}:" in text for key in CAPTION_FIELDS)


def example_reuse(records: Iterable[dict[str, Any]], variant: str) -> dict[str, float]:
    """输出里照抄示例取值的比例(每个探针词一条, 0~1)。"""
    rows = [r for r in records if r.get("variant") == variant]
    if not rows:
        return {}
    out: dict[str, float] = {}
    for field, word in reuse_probes():
        # 即使该变体的示例里没有这个探针词也统计: 它同时是「模型自发用这个词」的基线
        hit = 0
        for row in rows:
            parsed = row["parsed"]
            if field == "mood":
                if word in (parsed.get("mood") or []):
                    hit += 1
            elif str(parsed.get(field) or "") == word:
                hit += 1
        out[word] = hit / len(rows)
    return out


def mood_counts(records: Iterable[dict[str, Any]], variant: Optional[str] = None) -> Counter:
    counts: Counter = Counter()
    for row in records:
        if variant and row.get("variant") != variant:
            continue
        for m in row["parsed"].get("mood") or []:
            counts[m] += 1
    return counts


def agreement(
    base: Iterable[dict[str, Any]], other: Iterable[dict[str, Any]],
) -> float:
    """两个变体在同一单元上的情绪集合完全一致的比例(键 = unit_id)。"""
    base_map = {int(r["unit_id"]): set(r["parsed"].get("mood") or []) for r in base}
    other_map = {int(r["unit_id"]): set(r["parsed"].get("mood") or []) for r in other}
    shared = sorted(set(base_map) & set(other_map))
    if not shared:
        return 0.0
    same = sum(1 for uid in shared if base_map[uid] == other_map[uid])
    return same / len(shared)


def axis_grid(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """效价×唤醒 3×3 分布(缺值记为「缺」)。键形如 ``负面×低``。"""
    grid: dict[str, dict[str, int]] = defaultdict(dict)
    for row in records:
        parsed = row["parsed"]
        v = VALENCE_NAMES.get(parsed.get("valence"), "缺")
        a = AROUSAL_NAMES.get(parsed.get("arousal"), "缺")
        grid[v][a] = grid[v].get(a, 0) + 1
    return {v: dict(sorted(a.items())) for v, a in grid.items()}


def pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """皮尔逊相关系数; 样本不足或零方差时返回 None(不编一个数字出来)。"""
    n = min(len(xs), len(ys))
    if n < 3:
        return None
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    sxx = sum((x - mx) ** 2 for x in xs[:n])
    syy = sum((y - my) ** 2 for y in ys[:n])
    if sxx <= 0 or syy <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs[:n], ys[:n]))
    return sxy / math.sqrt(sxx * syy)


def variant_metrics(records: Iterable[dict[str, Any]], variant: str) -> dict[str, Any]:
    """单个变体的自动化指标(全部可核对, 不含任何"质量分"猜测)。"""
    rows = [r for r in records if r.get("variant") == variant]
    if not rows:
        return {"n": 0}
    n = len(rows)
    full = sum(1 for r in rows if field_count(r["parsed"]) == len(CAPTION_FIELDS))
    lines_ok = sum(1 for r in rows if line_complete(r.get("raw", "")))
    truncated = sum(1 for r in rows if r.get("truncated"))
    dropped = sum(1 for r in rows if not str(r["parsed"].get("description") or "").strip())
    seconds = [float(r.get("seconds") or 0.0) for r in rows if r.get("seconds")]
    counts = mood_counts(rows)
    reuse = example_reuse(rows, variant)
    return {
        "n": n,
        "complete_rate": full / n,
        "line_rate": lines_ok / n,
        "mean_fields": sum(field_count(r["parsed"]) for r in rows) / n,
        "truncated_rate": truncated / n,
        "dropped_rate": dropped / n,
        "mood_entropy": entropy(counts.values()),
        "mood_top": counts.most_common(3),
        "reuse": reuse,
        "seconds": (sum(seconds) / len(seconds)) if seconds else 0.0,
        "axis": axis_grid(rows),
    }


# ---------------------------------------------------------------- 抽帧与推理


def _frame_for(
    row: dict[str, Any], caps: dict[int, Any],
) -> tuple[Optional[Any], Optional[float]]:
    """取该单元的一帧(视频取中点, 图片直接读原图); 返回 ``(帧, 时刻)``。"""
    import cv2

    from .features import _read_at

    path = str(row["asset_path"])
    if row.get("asset_kind") == "image":
        from .media import read_image

        return read_image(path), None

    asset_id = int(row["asset_id"])
    entry = caps.get(asset_id)
    if entry is None:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            log.error("打不开视频, 跳过: %s", path)
            caps[asset_id] = (None, 0.0)
            return None, None
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        entry = (cap, fps)
        caps[asset_id] = entry
    cap, fps = entry
    if cap is None:
        return None, None
    from .models import MediaUnit

    start = float(row["start_time"] or 0.0)
    end = float(row["end_time"] if row["end_time"] is not None else start)
    t = start + (end - start) / 2.0
    unit = MediaUnit(index=int(row["idx"]), start_time=start, end_time=end)
    return _read_at(cap, t, fps, unit), t


def _release(caps: dict[int, Any]) -> None:
    for cap, _fps in caps.values():
        if cap is not None:
            cap.release()
    caps.clear()


def run(
    cfg: Config,
    *,
    limit: int = 200,
    seed: int = 0,
    variants: Optional[Sequence[str]] = None,
    out_dir: str = os.path.join("docs", "reports", "caption-ab"),
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """跑完整实验并落盘; 返回 ``{"summary": 路径, "records": n, ...}``。

    全程只读库: 候选池走 :func:`dbmod.readonly_caption_pool`, 不建
    :class:`dbmod.Database`(它会顺带跑 schema 迁移, 属于写操作)。
    """
    names = tuple(variants or CAPTION_PROMPT_VARIANTS)
    unknown = [v for v in names if v not in CAPTION_PROMPT_VARIANTS]
    if unknown:
        raise ValueError(f"未知变体: {', '.join(unknown)}; 可选 {CAPTION_PROMPT_VARIANTS}")

    path = db_path or dbmod.db_path(cfg)
    pool = dbmod.readonly_caption_pool(path, redo=True)
    if not pool:
        raise RuntimeError("候选池为空: 库里没有已描述的单元, 先跑 caption/analyze")
    picked = sample_units(pool, limit, seed)
    total = sum(len(v) for v in picked.values())
    log.info(
        "A/B 抽样: %d 条(production %d / asset-balanced %d), 变体 %s",
        total, len(picked[STRATUM_PRODUCTION]), len(picked[STRATUM_BALANCED]),
        "/".join(names),
    )

    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, "raw.jsonl")
    model_pack = captionmod.load_model(cfg.caption)
    if model_pack is None:
        raise RuntimeError("语义模型不可用(mlx-vlm 未装或加载失败)")
    version = captionmod.model_version()

    records: list[dict[str, Any]] = []
    caps: dict[int, Any] = {}
    started = time.time()
    try:
        with open(raw_path, "w", encoding="utf-8") as fh:
            for stratum in STRATA:
                rows = picked[stratum]
                for n, row in enumerate(rows, 1):
                    frame, t = _frame_for(row, caps)
                    if frame is None:
                        log.warning("取帧失败, 跳过单元 %s", row["id"])
                        continue
                    for variant in names:
                        variant_cfg = replace(
                            cfg.caption, prompt=build_caption_prompt_variant(variant)
                        )
                        t0 = time.time()
                        # 有意复用生产入口: A/B 必须走与 ``caption`` 完全相同的解析/合并
                        # 代码, 否则测的是两份实现的差异。单帧传入是实验设计(见模块 docstring),
                        # 不是为了省事 —— 三帧口径由独立实验单独验证。
                        res = captionmod._describe_frames([frame], model_pack, variant_cfg)
                        elapsed = time.time() - t0
                        parsed = res.to_dict()
                        record = {
                            "stratum": stratum,
                            "unit_id": int(row["id"]),
                            "asset_id": int(row["asset_id"]),
                            "asset": row.get("asset_name"),
                            "asset_kind": row.get("asset_kind"),
                            "idx": int(row["idx"]),
                            "frame_time": t,
                            "variant": variant,
                            "model": cfg.caption.model,
                            "model_version": version,
                            "max_tokens": cfg.caption.max_tokens,
                            "image_size": cfg.caption.image_size,
                            "truncated": bool(res.truncated),
                            "frame_count": int(res.frame_count or 0),
                            "support": res.support,
                            "seconds": round(elapsed, 3),
                            "raw": res.raw,
                            "parsed": parsed,
                        }
                        records.append(record)
                        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                        fh.flush()
                    if n % 5 == 0 or n == len(rows):
                        done = len(records)
                        elapsed_total = time.time() - started
                        eta = elapsed_total / max(1, done) * (total * len(names) - done)
                        log.info(
                            "[%s] %d/%d 单元, 已推理 %d 次(%.1f%%), 已用 %.0fs, 预计还需 %.0fs",
                            stratum, n, len(rows), done,
                            100.0 * done / max(1, total * len(names)),
                            elapsed_total, eta,
                        )
    finally:
        _release(caps)

    # 单元内配对: 同 unit_id 的三条(或 N 条)记录必须齐全才计入一致率
    by_unit: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        by_unit[int(rec["unit_id"])][str(rec["variant"])] = rec
    paired = {u: v for u, v in by_unit.items() if all(name in v for name in names)}

    summary = summarize(
        records, names, cfg, seed=seed, paired=paired, pool_size=len(pool),
        total_seconds=time.time() - started,
    )
    return _write_artifacts(out_dir, raw_path, records, names, paired, summary, seed=seed)


def _write_artifacts(
    out_dir: str,
    raw_path: str,
    records: Sequence[dict[str, Any]],
    names: Sequence[str],
    paired: dict[int, dict[str, dict[str, Any]]],
    summary: str,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """落盘 summary.md / 盲评表 / 映射表(run 与 resummarize 共用)。"""
    os.makedirs(out_dir, exist_ok=True)
    review_rows, key_rows = build_blind_review(paired, names, per_stratum=50, seed=seed)
    summary_path = os.path.join(out_dir, "summary.md")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write(summary)
    review_path = os.path.join(out_dir, "blind-review.csv")
    key_path = os.path.join(out_dir, "blind-key.csv")
    _write_csv(review_path, review_rows, _CSV_FIELDS)
    _write_csv(key_path, key_rows, ("review_id", "unit_id", "variant"))
    log.info(
        "产物已写出: summary=%s, 盲评 %d 行(映射见 %s)",
        summary_path, len(review_rows), key_path,
    )
    return {
        "summary": summary_path,
        "raw": raw_path,
        "blind_review": review_path,
        "blind_key": key_path,
        "records": len(records),
        "paired_units": len(paired),
    }


def resummarize(
    raw_path: str,
    *,
    out_dir: Optional[str] = None,
    seed: int = 0,
    cfg: Optional[Config] = None,
) -> dict[str, Any]:
    """用**当前解析器**重算已有 raw.jsonl 的指标并重写报告(不重跑推理)。

    解析器修 bug(例如「效价：中」这个别名)之后不该重跑 84 分钟推理: raw 里存的是模型
    原文, 修正只改变「怎么读」, 不改变「模型说了什么」。三版本用同一个解析器重算,
    对照仍然公平。
    """
    records: list[dict[str, Any]] = []
    with open(raw_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            fresh = captionmod._parse(str(rec.get("raw") or ""))
            rec["parsed"] = fresh.to_dict()
            rec["frame_count"] = int(fresh.frame_count or 0) or int(rec.get("frame_count") or 0)
            rec["support"] = fresh.support
            rec["truncated"] = bool(fresh.truncated)
            records.append(rec)
    if not records:
        raise RuntimeError(f"raw 为空: {raw_path}")

    names = tuple(dict.fromkeys(str(r.get("variant")) for r in records))
    paired: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        paired[int(rec["unit_id"])][str(rec["variant"])] = rec
    paired = {u: v for u, v in paired.items() if all(n in v for n in names)}

    summary = summarize(
        records, names, cfg or Config(), seed=seed, paired=paired,
        pool_size=len({int(r["unit_id"]) for r in records}),
        total_seconds=sum(float(r.get("seconds") or 0.0) for r in records),
        note="本报告由 `caption-ab --from-raw` 按**当前解析器**重算, 未重跑推理",
    )
    return _write_artifacts(
        out_dir or os.path.dirname(os.path.abspath(raw_path)),
        raw_path, records, names, paired, summary, seed=seed,
    )


# ---------------------------------------------------------------- 报告


def _pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _metrics_table(records: Sequence[dict[str, Any]], names: Sequence[str]) -> list[str]:
    lines = [
        "| 变体 | n | 13 行齐全率 | 13 字段可解析率 | 平均字段数 | 撞上限率 "
        "| 退化丢弃率 | 情绪熵(bit) | 单条耗时 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for variant in names:
        m = variant_metrics(records, variant)
        if not m.get("n"):
            lines.append(f"| {variant} | 0 | — | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {variant} | {m['n']} | {_pct(m['line_rate'])} | {_pct(m['complete_rate'])} "
            f"| {m['mean_fields']:.2f} "
            f"| {_pct(m['truncated_rate'])} | {_pct(m['dropped_rate'])} "
            f"| {m['mood_entropy']:.3f} | {m['seconds']:.2f}s |"
        )
    return lines


def _reuse_table(records: Sequence[dict[str, Any]], names: Sequence[str]) -> list[str]:
    probes = reuse_probes()
    header = "| 变体 | " + " | ".join(word for _f, word in probes) + " |"
    lines = [header, "|" + "---|" * (len(probes) + 1)]
    for variant in names:
        m = variant_metrics(records, variant)
        reuse = m.get("reuse") or {}
        cells = " | ".join(_pct(reuse.get(word, 0.0)) for _f, word in probes)
        lines.append(f"| {variant} | {cells} |")
    return lines


def _agreement_table(
    names: Sequence[str], paired: dict[int, dict[str, dict[str, Any]]],
) -> list[str]:
    lines = ["| 对比 | 情绪集合一致率 |", "|---|---|"]
    base = "base" if "base" in names else names[0]
    base_rows = [v[base] for v in paired.values() if base in v]
    for variant in names:
        if variant == base:
            continue
        other_rows = [v[variant] for v in paired.values() if variant in v]
        lines.append(f"| {base} vs {variant} | {_pct(agreement(base_rows, other_rows))} |")
    return lines


def _axis_table(records: Sequence[dict[str, Any]], names: Sequence[str]) -> list[str]:
    lines = ["| 变体 | 负面 | 中性 | 正面 | 缺失 |", "|---|---|---|---|---|"]
    for variant in names:
        grid = axis_grid([r for r in records if r.get("variant") == variant])
        cells = []
        for v in ("负面", "中性", "正面", "缺"):
            row = grid.get(v) or {}
            cells.append(str(sum(row.values())) if row else "0")
        lines.append(f"| {variant} | " + " | ".join(cells) + " |")
    return lines


def summarize(
    records: Sequence[dict[str, Any]],
    names: Sequence[str],
    cfg: Config,
    *,
    seed: int,
    paired: dict[int, dict[str, dict[str, Any]]],
    pool_size: int,
    total_seconds: float,
    note: str = "",
) -> str:
    """生成 summary.md: 三版本五指标对比 + 分层结论。"""
    stamps = time.strftime("%Y-%m-%d %H:%M:%S")
    units = len(paired)
    first = records[0] if records else {}
    model = first.get("model") or cfg.caption.model
    max_tokens = first.get("max_tokens") or cfg.caption.max_tokens
    image_size = first.get("image_size") or cfg.caption.image_size
    lines = [
        "# caption 提示词 A/B 实验",
        "",
        f"- 生成时间: {stamps}",
        f"- 模型: `{model}`",
        f"- 预算: max_tokens={max_tokens}, image_size={image_size}, 单帧",
        f"- 候选池: {pool_size} 条已描述单元; 抽样 {units} 条配对(每单元 {len(names)} 个变体)",
        f"- 种子: {seed}(同种子可复现)",
        f"- 总推理耗时: {total_seconds / 60:.1f} 分钟({len(records)} 次推理)",
        *([f"- 备注: {note}"] if note else []),
        "",
        "> 熵高不代表更准; 结论以 `blind-review.csv` 的人工 1~5 分为准",
        "> (`caption-ab --score scores.csv --key blind-key.csv`)。",
        "",
        "## 总表",
        "",
        "### 字段完整率与退化",
        "",
        *_metrics_table(records, names),
        "",
        "### 示例词复用率(输出里照抄示例取值的比例)",
        "",
        *_reuse_table(records, names),
        "",
        "### 情绪分布(前 3)",
        "",
    ]
    for variant in names:
        m = variant_metrics(records, variant)
        tops = ", ".join(f"{tag} {cnt}" for tag, cnt in (m.get("mood_top") or [])) or "—"
        lines.append(f"- **{variant}**: {tops}")
    lines += [
        "",
        "### 跨变体一致率",
        "",
        *_agreement_table(names, paired),
        "",
        "### 效价分布(3×3 的效价维度计数)",
        "",
        *_axis_table(records, names),
        "",
        "## 分层结论",
        "",
    ]
    for stratum in STRATA:
        subset = [r for r in records if r.get("stratum") == stratum]
        if not subset:
            continue
        lines.append(f"### {stratum}")
        lines.append("")
        lines += _metrics_table(subset, names)
        lines.append("")
        lines += _reuse_table(subset, names)
        lines.append("")

    lines += [
        "## 观察(自动生成, 只陈述数字)",
        "",
        *_auto_observations(records, names),
        "",
        "## 原始数据",
        "",
        "- `raw.jsonl`: 每条记录的 raw 输出 + 解析结果 + 耗时 + 截断标记",
        "- `blind-review.csv`: 盲评表(每层最多 50 个单元 × 变体数; 隐藏变体列, 行序打散)",
        "- `blind-key.csv`: review_id -> 变体映射, **打分的人不要看这个文件**",
        "",
    ]
    return "\n".join(lines)


def _auto_observations(records: Sequence[dict[str, Any]], names: Sequence[str]) -> list[str]:
    out: list[str] = []
    metrics = {v: variant_metrics(records, v) for v in names}
    if "base" in metrics and "no_examples" in metrics:
        b, ne = metrics["base"], metrics["no_examples"]
        if b.get("n") and ne.get("n"):
            out.append(
                f"- 去掉示例后: 13 行齐全率 {_pct(b['line_rate'])} -> "
                f"{_pct(ne['line_rate'])}, 13 字段可解析率 "
                f"{_pct(b['complete_rate'])} -> {_pct(ne['complete_rate'])}; "
                f"撞上限率 {_pct(b['truncated_rate'])} -> {_pct(ne['truncated_rate'])}。"
                "行齐全率掉 = 模型漏写字段; 可解析率另受「取值不在词表」影响。"
            )
    if "base" in metrics and "balanced" in metrics:
        b, bal = metrics["base"], metrics["balanced"]
        mood_word = reuse_probes()[0][1]
        base_reuse = (b.get("reuse") or {}).get(mood_word, 0.0)
        bal_reuse = (bal.get("reuse") or {}).get(mood_word, 0.0)
        out.append(
            f"- 「{mood_word}」照抄率: base {_pct(base_reuse)} vs balanced {_pct(bal_reuse)}。"
        )
        out.append(
            f"- 情绪熵: base {b['mood_entropy']:.3f} vs balanced "
            f"{bal['mood_entropy']:.3f}(熵上升只说明更分散, 不说明更准)。"
        )
    if not out:
        out.append("- 单变体运行, 无可对比项。")
    return out


def build_blind_review(
    paired: dict[int, dict[str, dict[str, Any]]],
    names: Sequence[str],
    *,
    per_stratum: int = 50,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """生成盲评表与映射表: 每层取 ``per_stratum`` 条, 三版本行序打散。"""
    rng = random.Random(seed * 7 + 3)
    picked: list[dict[str, dict[str, Any]]] = []
    for stratum in STRATA:
        pool = [
            v for v in paired.values()
            if next(iter(v.values())).get("stratum") == stratum
        ]
        pool.sort(key=lambda v: int(next(iter(v.values()))["unit_id"]))
        if len(pool) > per_stratum:
            pool = rng.sample(pool, per_stratum)
        picked.extend(pool)

    rows: list[dict[str, Any]] = []
    for unit in picked:
        for variant in names:
            rec = unit.get(variant)
            if rec is None:
                continue
            parsed = rec["parsed"]
            rows.append({
                "stratum": rec.get("stratum", ""),
                "unit_id": rec["unit_id"],
                "asset": rec.get("asset", ""),
                "frame_time": "" if rec.get("frame_time") is None else f"{rec['frame_time']:.1f}",
                "description": str(parsed.get("description") or "").replace("\n", " / "),
                "mood": "/".join(parsed.get("mood") or []),
                "valence": "" if parsed.get("valence") is None else f"{parsed['valence']:+g}",
                "arousal": "" if parsed.get("arousal") is None else f"{parsed['arousal']:g}",
                "shot_scale": parsed.get("shot_scale") or "",
                "content": parsed.get("content") or "",
                "crowd": parsed.get("crowd") or "",
                "era": parsed.get("era") or "",
                "usage": parsed.get("usage") or "",
                "objects": parsed.get("objects") or "",
                "fields_ok": field_count(parsed),
                "score": "",
                "note": "",
                "_variant": variant,
            })
    rng.shuffle(rows)
    review: list[dict[str, Any]] = []
    key: list[dict[str, Any]] = []
    for n, row in enumerate(rows, 1):
        review_id = f"r{n:04d}"
        variant = row.pop("_variant")
        review.append({"review_id": review_id, **row})
        key.append({"review_id": review_id, "unit_id": row["unit_id"], "variant": variant})
    return review, key


def _write_csv(path: str, rows: list[dict[str, Any]], fields: Sequence[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fields})


# ---------------------------------------------------------------- 打分汇总


def score_report(
    scores_csv: str,
    key_csv: str,
    *,
    out_dir: str = os.path.join("docs", "reports", "caption-ab"),
) -> str:
    """人工打分汇总: 按变体聚合均值 + 与「字段完整数」的相关性。"""
    key = {row["review_id"]: row for row in _read_csv(key_csv)}
    scores: dict[str, list[float]] = defaultdict(list)
    strata: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    per_unit: dict[str, dict[str, float]] = defaultdict(dict)
    pairs: list[tuple[float, float]] = []
    review = {row["review_id"]: row for row in _read_csv(scores_csv)}
    for review_id, row in review.items():
        raw = str(row.get("score") or "").strip()
        if not raw:
            continue
        try:
            value = float(raw)
        except ValueError:
            log.warning("跳过非数字打分: %s=%r", review_id, raw)
            continue
        meta = key.get(review_id)
        if meta is None:
            log.warning("打分表里有未登记的行: %s", review_id)
            continue
        variant = meta["variant"]
        scores[variant].append(value)
        strata[variant][str(row.get("stratum") or "")].append(value)
        per_unit[str(meta["unit_id"])][variant] = value
        try:
            fields = float(row.get("fields_ok") or 0)
        except ValueError:
            fields = 0.0
        pairs.append((value, fields))

    # 配对胜负: 同一 unit_id 内的版本互相比较(并列各记半场), 比跨条均值更能抗个体差异
    wins: Counter = Counter()
    for unit_scores in per_unit.values():
        if len(unit_scores) < 2:
            continue
        best = max(unit_scores.values())
        winners = [v for v, s in unit_scores.items() if s == best]
        for v in winners:
            wins[v] += 1.0 / len(winners)

    lines = ["# 盲评打分汇总", "", f"- 有效打分: {sum(len(v) for v in scores.values())} 条", ""]
    lines += [
        "| 变体 | n | 平均分 | ≥4 分占比 | 配对比胜场 | 最高 | 最低 |",
        "|---|---|---|---|---|---|---|",
    ]
    for variant in sorted(scores):
        values = scores[variant]
        good = sum(1 for v in values if v >= 4.0) / len(values)
        lines.append(
            f"| {variant} | {len(values)} | {sum(values) / len(values):.2f} "
            f"| {_pct(good)} | {wins[variant]:.1f} "
            f"| {max(values):.1f} | {min(values):.1f} |"
        )
    if not scores:
        lines.append("| — | 0 | — | — | — | — | — |")
    lines += ["", "## 分层", "", "| 变体 | 层 | n | 平均分 |", "|---|---|---|---|"]
    for variant in sorted(strata):
        for stratum in sorted(strata[variant]):
            values = strata[variant][stratum]
            lines.append(
                f"| {variant} | {stratum or '—'} | {len(values)} "
                f"| {sum(values) / len(values):.2f} |"
            )
    corr = pearson([p[0] for p in pairs], [p[1] for p in pairs])
    lines += [
        "",
        "## 与自动指标的相关性",
        "",
        f"- 人工分 vs 字段完整数(13 制): "
        + ("样本不足, 无法计算" if corr is None else f"r = {corr:+.3f}"),
        "",
        "> 相关性只说明「字段多的输出是否更容易拿高分」, 不能替代逐条检查。",
        "",
    ]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "score-report.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path


def _read_csv(path: str) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]
