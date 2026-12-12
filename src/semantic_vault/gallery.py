"""Release 3: 缩略图回填 + 静态 HTML 素材页(零依赖, 单文件, 直接双击打开)。

- 缩略图按需生成: 视频取切片中点帧、图片直接缩放、音频画真实波形,
  路径写回 ``units.thumbnail_path``;
- 素材页内联 CSS/JS, 客户端筛选(关键词/标签/资产/是否广告), 视频用
  ``file:///...#t=秒`` 跳到该时间点, 音频可直接试听。
"""
from __future__ import annotations

import html
import json
import logging
import os
import urllib.parse
from typing import Any, Optional

import cv2

from .config import Config
from .db import Database
from .models import KIND_AUDIO, KIND_IMAGE, KIND_VIDEO

log = logging.getLogger(__name__)

THUMB_WIDTH = 320


def thumb_dir(cfg: Config) -> str:
    return os.path.join(cfg.output.dir, "thumbs")


def _thumb_path(cfg: Config, unit_id: int, ext: str = "jpg") -> str:
    return os.path.join(thumb_dir(cfg), f"{unit_id:06d}.{ext}")


def grab_frame(cap: Any, t: float, width: int = THUMB_WIDTH) -> Optional[Any]:
    """按秒取一帧并缩到指定宽度。"""
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(0.0, t) * fps))
    else:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    h, w = frame.shape[:2]
    if w > width:
        scale = width / float(w)
        frame = cv2.resize(frame, (width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return frame


def _save_scaled(src_path: str, dst: str, width: int) -> bool:
    """图片直接读入(单帧, 按 EXIF 摆正)并缩放保存。"""
    from .media import read_image

    img = read_image(src_path)
    if img is None:
        return False
    h, w = img.shape[:2]
    if w > width:
        scale = width / float(w)
        img = cv2.resize(img, (width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return bool(cv2.imwrite(dst, img, [int(cv2.IMWRITE_JPEG_QUALITY), 82]))


def generate_thumbnails(
    db: Database,
    cfg: Config,
    asset_id: Optional[int] = None,
    force: bool = False,
    width: int = THUMB_WIDTH,
) -> int:
    """给缺缩略图的单元补图(视频取中点帧/图片缩放/音频波形); 返回新生成的张数。"""
    from . import audio as audiomod

    os.makedirs(thumb_dir(cfg), exist_ok=True)
    sql = """SELECT u.id, u.asset_id, u.idx, u.start_time, u.end_time, u.thumbnail_path,
                    a.kind, a.path AS asset_path
               FROM units u JOIN assets a ON a.id = u.asset_id"""
    params: list[Any] = []
    if asset_id is not None:
        sql += " WHERE u.asset_id = ?"
        params.append(int(asset_id))
    sql += " ORDER BY u.asset_id, u.idx"
    rows = [dict(r) for r in db.conn.execute(sql, params)]

    made = 0
    current_asset: Optional[int] = None
    cap = None
    try:
        for row in rows:
            kind = row.get("kind") or KIND_VIDEO
            # 波形用 PNG(线条+底色无损), 视频帧/图片用 JPEG(体积小)
            dst = _thumb_path(cfg, int(row["id"]), "png" if kind == KIND_AUDIO else "jpg")
            if not force and row["thumbnail_path"] and os.path.exists(row["thumbnail_path"]):
                continue
            ok = False
            if kind == KIND_IMAGE:
                ok = _save_scaled(row["asset_path"], dst, width)
            elif kind == KIND_AUDIO:
                ok = audiomod.waveform_thumbnail(
                    row["asset_path"], dst,
                    start=row["start_time"], end=row["end_time"],
                    width=width, height=max(90, int(width * 0.4)),
                )
            else:
                if current_asset != int(row["asset_id"]):
                    if cap is not None:
                        cap.release()
                    cap = cv2.VideoCapture(row["asset_path"])
                    current_asset = int(row["asset_id"])
                if cap is not None and cap.isOpened():
                    mid = ((row["start_time"] or 0.0) + (row["end_time"] or 0.0)) / 2.0
                    frame = grab_frame(cap, mid, width=width)
                    ok = frame is not None and bool(
                        cv2.imwrite(dst, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                    )
                else:
                    log.warning("打不开视频, 跳过缩略图: asset_id=%s", row["asset_id"])
            if not ok:
                continue
            db.conn.execute(
                "UPDATE units SET thumbnail_path = ? WHERE id = ?", (dst, row["id"])
            )
            made += 1
            if made % 200 == 0:
                db.commit()
                log.info("缩略图进度: %d", made)
    finally:
        if cap is not None:
            cap.release()
        db.commit()
    return made


def _file_url(path: str, t: Optional[float] = None) -> str:
    base = f"file://{urllib.parse.quote(os.path.abspath(path))}"
    return f"{base}#t={max(0.0, t):.2f}" if t is not None else base


def _fmt_time(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def _load_rows(db: Database) -> list[dict[str, Any]]:
    from .events import ad_unit_ids

    rows = []
    for r in db.conn.execute(
        """SELECT s.id, s.idx, s.start_time, s.end_time, s.duration,
                  s.shot_type, s.content, s.description, s.ocr_text,
                  s.thumbnail_path, s.clip_path,
                  a.id AS asset_id, a.name AS asset_name, a.path AS asset_path,
                  a.kind AS kind,
                  (SELECT GROUP_CONCAT(t.name, ',')
                     FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id
                    WHERE ut.unit_id = s.id) AS tags
             FROM units s JOIN assets a ON a.id = s.asset_id
            ORDER BY a.id, s.idx"""
    ):
        d = dict(r)
        d["tags"] = sorted(t for t in (d.get("tags") or "").split(",") if t)
        rows.append(d)
    ads = ad_unit_ids(db)
    for r in rows:
        r["is_ad"] = int(r["id"]) in ads
    return rows


_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{
  --bg: #0f1115; --card: #171a21; --line: #262b36; --fg: #e8ecf3;
  --muted: #9aa4b2; --accent: #4c8dff; --ad: #ff5c5c; --ok: #38d39f;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--bg); color: var(--fg);
  font: 14px/1.6 -apple-system, "PingFang SC", "Helvetica Neue", sans-serif; }}
header {{ position: sticky; top: 0; z-index: 10; background: rgba(15,17,21,.94);
  backdrop-filter: blur(8px); border-bottom: 1px solid var(--line); padding: 14px 20px; }}
h1 {{ margin: 0 0 8px; font-size: 18px; font-weight: 600; letter-spacing: .3px; }}
.stats {{ color: var(--muted); font-size: 12px; }}
.toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; align-items: center; }}
input[type=search], select {{
  background: #11151c; color: var(--fg); border: 1px solid var(--line);
  border-radius: 8px; padding: 7px 10px; font-size: 13px; outline: none; min-width: 180px;
}}
input[type=search]:focus, select:focus {{ border-color: var(--accent); }}
.toggle {{ display: inline-flex; align-items: center; gap: 6px; color: var(--muted);
  font-size: 13px; cursor: pointer; user-select: none; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; max-height: 88px; overflow: auto; }}
.chip {{ border: 1px solid var(--line); border-radius: 999px; padding: 3px 10px;
  font-size: 12px; color: var(--muted); cursor: pointer; white-space: nowrap; }}
.chip.on {{ border-color: var(--accent); color: var(--fg); background: rgba(76,141,255,.16); }}
main {{ padding: 18px 20px 60px; }}
.grid {{ display: grid; gap: 14px;
  grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); }}
.card {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  overflow: hidden; display: flex; flex-direction: column; }}
.card.ad {{ border-color: rgba(255,92,92,.55); }}
.thumb {{ position: relative; aspect-ratio: 16/9; background: #0b0d12; }}
.thumb img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
.thumb .none {{ display: flex; align-items: center; justify-content: center;
  height: 100%; color: #4a5464; font-size: 12px; }}
.badge {{ position: absolute; left: 8px; bottom: 8px; background: rgba(0,0,0,.72);
  border-radius: 6px; padding: 2px 7px; font-size: 11px; color: #fff; }}
.badge.ad {{ left: auto; right: 8px; background: var(--ad); font-weight: 600; }}
.body {{ padding: 10px 12px 12px; display: flex; flex-direction: column; gap: 6px; }}
.meta {{ color: var(--muted); font-size: 12px; display: flex; justify-content: space-between; gap: 8px; }}
.desc {{ font-size: 12.5px; color: #c8d0dc; display: -webkit-box; -webkit-line-clamp: 3;
  -webkit-box-orient: vertical; overflow: hidden; }}
.tags {{ display: flex; flex-wrap: wrap; gap: 4px; }}
.tag {{ background: rgba(76,141,255,.12); color: #a9c4ff; border-radius: 4px;
  padding: 1px 6px; font-size: 11px; }}
a.play {{ margin-top: 2px; color: var(--accent); font-size: 12px; text-decoration: none; }}
a.play:hover {{ text-decoration: underline; }}
.empty {{ color: var(--muted); text-align: center; padding: 60px 0; }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <div class="stats" id="stats"></div>
  <div class="toolbar">
    <input type="search" id="q" placeholder="搜索描述 / 标签…">
    <select id="video"><option value="">全部资产</option></select>
    <label class="toggle"><input type="checkbox" id="hideAds"> 隐藏广告切片</label>
    <label class="toggle"><input type="checkbox" id="onlyThumb"> 只看有缩略图</label>
  </div>
  <div class="chips" id="chips"></div>
</header>
<main>
  <div class="grid" id="grid"></div>
  <div class="empty" id="empty" style="display:none">没有匹配的切片</div>
</main>
<script>
const DATA = {data};
const grid = document.getElementById('grid');
const chips = document.getElementById('chips');
const q = document.getElementById('q');
const videoSel = document.getElementById('video');
const hideAds = document.getElementById('hideAds');
const onlyThumb = document.getElementById('onlyThumb');
const empty = document.getElementById('empty');
const activeTags = new Set();
const KIND_LABEL = {{video: '视频', audio: '音频', image: '图片'}};

const assets = [...new Set(DATA.map(d => d.asset_name))];
for (const v of assets) {{
  const o = document.createElement('option'); o.value = v; o.textContent = v;
  videoSel.appendChild(o);
}}
const allTags = {{}};
for (const d of DATA) for (const t of d.tags) allTags[t] = (allTags[t] || 0) + 1;
Object.entries(allTags).sort((a, b) => b[1] - a[1]).slice(0, 40).forEach(([t, n]) => {{
  const el = document.createElement('div');
  el.className = 'chip'; el.textContent = `${{t}} ${{n}}`;
  el.onclick = () => {{
    activeTags.has(t) ? activeTags.delete(t) : activeTags.add(t);
    el.classList.toggle('on'); render();
  }};
  chips.appendChild(el);
}});

function match(d) {{
  if (hideAds.checked && d.is_ad) return false;
  if (onlyThumb.checked && !d.thumb) return false;
  if (videoSel.value && d.asset_name !== videoSel.value) return false;
  for (const t of activeTags) if (!d.tags.includes(t)) return false;
  const kw = q.value.trim().toLowerCase();
  if (kw) {{
    const hay = (d.description + ' ' + d.ocr + ' ' + d.tags.join(' ') + ' ' + d.asset_name).toLowerCase();
    if (!hay.includes(kw)) return false;
  }}
  return true;
}}

function esc(s) {{
  return String(s).replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
}}

function render() {{
  const rows = DATA.filter(match);
  document.getElementById('stats').textContent =
    `显示 ${{rows.length}} / ${{DATA.length}} 个单元 · ${{assets.length}} 个资产 · ` +
    `广告单元 ${{DATA.filter(d => d.is_ad).length}}`;
  empty.style.display = rows.length ? 'none' : 'block';
  grid.innerHTML = rows.map(d => `
    <article class="card ${{d.is_ad ? 'ad' : ''}}">
      <div class="thumb">
        ${{d.thumb ? `<img loading="lazy" src="${{esc(d.thumb)}}" alt="">`
                   : `<div class="none">无缩略图</div>`}}
        <span class="badge">${{d.time}}</span>
        ${{(d.kind === 'audio' && d.duration) ? `<span class="badge">${{d.duration.toFixed(1)}}s</span>` : ''}}
        ${{d.is_ad ? '<span class="badge ad">广告</span>' : ''}}
      </div>
      <div class="body">
        <div class="meta"><span>${{esc(d.asset_name)}}</span><span>${{KIND_LABEL[d.kind] || d.kind}} #${{d.idx}}</span></div>
        <div class="desc">${{esc(d.description || d.ocr || '(无描述)')}}</div>
        ${{d.kind === 'audio'
            ? `<audio controls preload="none" src="${{esc(d.play)}}" style="width:100%"></audio>`
            : ''}}
        <div class="tags">${{d.tags.slice(0, 8).map(t => `<span class="tag">${{esc(t)}}</span>`).join('')}}</div>
        <a class="play" href="${{esc(d.play)}}" target="_blank" rel="noopener">${{d.kind === 'video' ? '跳到源视频 ' + d.time : '打开源文件'}}</a>
      </div>
    </article>`).join('');
}}

q.addEventListener('input', render);
videoSel.addEventListener('change', render);
hideAds.addEventListener('change', render);
onlyThumb.addEventListener('change', render);
render();
</script>
</body>
</html>
"""


def build_gallery(
    db: Database,
    cfg: Config,
    out_path: Optional[str] = None,
    title: str = "素材库",
) -> str:
    """生成静态 HTML 素材页, 返回文件路径。"""
    out_path = out_path or os.path.join(cfg.output.dir, "gallery.html")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    base = os.path.dirname(os.path.abspath(out_path))

    payload = []
    for row in _load_rows(db):
        kind = row.get("kind") or KIND_VIDEO
        thumb = row.get("thumbnail_path") or ""
        if thumb and os.path.exists(thumb):
            rel = os.path.relpath(thumb, base)
            thumb = rel.replace(os.sep, "/")
        elif kind == KIND_IMAGE and row.get("asset_path"):
            # 图片本身就是缩略图, 没生成缩略图时直接引用源文件
            thumb = os.path.relpath(row["asset_path"], base).replace(os.sep, "/")
        else:
            thumb = ""
        start = row.get("start_time")
        end = row.get("end_time")
        if start is None or end is None:
            time_label = "—"
        else:
            time_label = f"{_fmt_time(float(start))}-{_fmt_time(float(end))}"
        play_time = float(start) if (kind == KIND_VIDEO and start is not None) else None
        payload.append(
            {
                "id": int(row["id"]),
                "idx": int(row["idx"]),
                "kind": kind,
                "asset_name": row["asset_name"],
                "time": time_label,
                "duration": round(float(row["duration"]), 2) if row.get("duration") is not None else None,
                "description": (row.get("description") or "").replace("\n", " / "),
                "ocr": (row.get("ocr_text") or "").replace("\n", " "),
                "tags": row["tags"],
                "thumb": thumb,
                "is_ad": bool(row["is_ad"]),
                "play": _file_url(row["asset_path"], play_time),
            }
        )

    data = json.dumps(payload, ensure_ascii=False)
    document = _HTML.format(title=html.escape(title), data=data)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(document)
    return out_path
