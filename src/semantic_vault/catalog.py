"""素材清单导出: 把库里的音频素材整理成下游编排/混音系统可直接消费的契约。

字段设计原则: **素材层能算、下游不会自己算**的东西才放进来 ——

- ``usable``: 去掉开头淡入爬升与结尾淡出后的可用区间(用单位: 秒);
- ``loopable``: 是否适合无缝循环铺底(静音占比低 + 无长淡变 + 够长);
- ``loudness_dbfs`` / ``peak_dbfs``: 前置增益与限幅的依据, 不用下游再测。

``loopable`` 是启发式结论, 同时在 ``loopable_rule`` 里写清判据,
避免被当成绝对事实。数值全部来自 DSP, 不再解码音频。
"""
from __future__ import annotations

import csv
import json
import os
from typing import Any, Optional

from . import role as rolemod
from .db import Database

CATALOG_SCHEMA = "semantic-vault/catalog@1"

# loopable 的启发式判据(写进输出, 便于复核)
LOOPABLE_RULE = "duration>=5 and silence_ratio<=0.05 and fade_in<=0.2 and fade_out<=0.2"


def usable_range(
    duration: Optional[float], fade_in: Optional[float], fade_out: Optional[float]
) -> list[float]:
    """可用区间 ``[start, end]``: 去掉淡入爬升段与尾音淡出。

    淡入淡出缺失(``None``)按 0 处理; 算出来不比原始区间短时退回整段,
    避免 ``fade_out`` 大于时长时得到负数区间。
    """
    dur = max(0.0, float(duration or 0.0))
    start = max(0.0, float(fade_in or 0.0))
    end = dur - max(0.0, float(fade_out or 0.0))
    if end - start <= 0.05:
        return [0.0, round(dur, 3)]
    return [round(start, 3), round(end, 3)]


def is_loopable(
    duration: Optional[float],
    silence_ratio: Optional[float],
    fade_in: Optional[float],
    fade_out: Optional[float],
) -> bool:
    """是否适合循环: 太短/静音多/两端有长淡变都不适合。"""
    return (
        float(duration or 0.0) >= 5.0
        and float(silence_ratio or 0.0) <= 0.05
        and float(fade_in or 0.0) <= 0.2
        and float(fade_out or 0.0) <= 0.2
    )


def _round(value: Any, digits: int = 3) -> Optional[float]:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def build_rows(db: Database, role: Optional[str] = None) -> list[dict[str, Any]]:
    """一行一个音频单元(当前配置下一资产一行)。"""
    units = db.audio_units(role=role)
    tags_by_unit = db.unit_tags_detail([int(u["id"]) for u in units])
    rows: list[dict[str, Any]] = []
    for u in units:
        duration = _round(u.get("duration"), 3) or 0.0
        fade_in = _round(u.get("fade_in"), 3) or 0.0
        fade_out = _round(u.get("fade_out"), 3) or 0.0
        rows.append(
            {
                "asset_id": int(u["asset_id"]),
                "unit_id": int(u["id"]),
                "path": u.get("asset_path"),
                "file": u.get("asset_name"),
                "role": u.get("audio_role") or "unknown",
                "role_label": rolemod.role_label(u.get("audio_role") or ""),
                "role_source": u.get("role_source"),
                "role_score": _round(u.get("role_score"), 4),
                "role_margin": _round(u.get("role_margin"), 4),
                "role_second": u.get("role_second"),
                "duration": duration,
                "sample_rate": u.get("sample_rate"),
                "channels": u.get("channels"),
                "loudness_dbfs": _round(u.get("loudness_db"), 2),
                "peak_dbfs": _round(u.get("peak_db"), 2),
                "silence_ratio": _round(u.get("silence_ratio"), 4),
                "fade_in": fade_in,
                "fade_out": fade_out,
                "usable": usable_range(duration, fade_in, fade_out),
                "loopable": is_loopable(
                    duration, u.get("silence_ratio"), fade_in, fade_out
                ),
                "loopable_rule": LOOPABLE_RULE,
                "bpm": _round(u.get("bpm"), 2),
                "onset_rate": _round(u.get("onset_rate"), 3),
                "spectral_centroid": _round(u.get("spectral_centroid"), 1),
                "tags": [
                    {"name": t["name"], "source": t["source"], "score": _round(t["score"], 4)}
                    for t in tags_by_unit.get(int(u["id"]), [])
                ],
            }
        )
    return rows


def write(
    rows: list[dict[str, Any]], out_path: str, fmt: str = "json",
    root: Optional[str] = None,
) -> None:
    """写清单; JSON 带 schema/生成时间, CSV 把标签压成一列。"""
    directory = os.path.dirname(os.path.abspath(out_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    if fmt == "json":
        from datetime import datetime, timezone

        payload = {
            "schema": CATALOG_SCHEMA,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "root": root,
            "count": len(rows),
            "assets": rows,
        }
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        return
    data = []
    for row in rows:
        item = {k: v for k, v in row.items() if k != "tags"}
        item["tags"] = "、".join(t["name"] for t in row["tags"])
        item["usable"] = "-".join(f"{v:g}" for v in row["usable"])
        data.append(item)
    fieldnames = list(data[0].keys()) if data else [
        "asset_id", "unit_id", "path", "file", "role", "duration",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)


def summarize(rows: list[dict[str, Any]]) -> str:
    """给终端看的一行摘要(按用途计数)。"""
    from collections import Counter

    from . import role as rolemod

    counts = Counter(row["role"] for row in rows)
    parts = [f"{rolemod.role_label(r)} {n}" for r, n in counts.most_common()]
    total = sum(float(row["duration"] or 0.0) for row in rows)
    return f"{len(rows)} 条, 共 {total / 60.0:.1f} 分钟; " + " / ".join(parts)
