/**
 * 单元详情抽屉：媒体预览（视频 seek/stop、音频试听、图片原图）、
 * 标签增删（source=user）、描述编辑（description_source=user）。
 */
import { toast } from './shell.ts';

interface UnitTag {
  name: string;
  category: string;
  source: string;
  score: number | null;
  status: string | null;
  /** 多帧证据: 3 帧里 2 帧支持 -> "2/3"；单帧/无证据是 null，不显示。 */
  supportCount?: number | null;
  frameCount?: number | null;
}

interface UnitMedia {
  kind: string;
  video: string;
  audio: string;
  image: string;
  thumb: string | null;
  /** 源文件有音轨才挂 <audio>；否则 /audio 会回 415。 */
  hasAudio?: boolean;
}

interface DrawerUnit {
  id: number;
  asset_id: number;
  idx: number;
  start_time: number | null;
  end_time: number | null;
  duration: number | null;
  description: string | null;
  description_source: string | null;
  ocr_text: string | null;
  shot_type: string | null;
  content: string | null;
  pace: string | null;
  audio: string | null;
  suggested_use: string | null;
  /** 情绪双轴（ADR 0009）：连续坐标，NULL = 没判出来，不是 0。 */
  valence: number | null;
  arousal: number | null;
  emotion_model: string | null;
  text_lines: number | null;
  subtitle_band: number | null;
  tags: UnitTag[];
  is_ad: boolean;
  asset_name: string;
  asset_kind: string;
  features: Record<string, unknown> | null;
  featuresList?: { label: string; value: string }[];
  neighbors: { prev: number | null; next: number | null };
  media: UnitMedia;
}

const drawer = document.getElementById('unit-drawer');
const body = document.getElementById('drawer-body');
const titleEl = document.getElementById('drawer-title');
const subEl = document.getElementById('drawer-sub');

let lastFocus: HTMLElement | null = null;
let saveTimer: number | undefined;

function esc(value: unknown): string {
  return String(value ?? '').replace(/[&<>"']/g, (ch) => {
    switch (ch) {
      case '&':
        return '&amp;';
      case '<':
        return '&lt;';
      case '>':
        return '&gt;';
      case '"':
        return '&quot;';
      default:
        return '&#39;';
    }
  });
}

function clock(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return '—';
  const total = Math.max(0, Math.round(seconds));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

function rangeText(unit: DrawerUnit): string {
  if (unit.start_time === null || unit.end_time === null) return '无时间轴';
  return `${clock(unit.start_time)}–${clock(unit.end_time)} · ${(unit.duration ?? 0).toFixed(1)}s`;
}

/** 情绪双轴：库里存的是档位数值，这里只做显示映射（缺失显示 —）。 */
const VALENCE_TEXT: Record<string, string> = { '-1': '负面', '0': '中性', '1': '正面' };
const AROUSAL_TEXT: Record<string, string> = { '0': '低', '1': '中', '2': '高' };

function axisText(value: number | null, table: Record<string, string>): string {
  if (value === null || value === undefined) return '—';
  const key = String(value);
  return table[key] ? `${table[key]} (${value > 0 ? '+' : ''}${value})` : String(value);
}

const SOURCE_LABELS: Record<string, string> = {
  user: '人工',
  vlm: 'VLM',
  clap: 'CLAP',
  cv: 'CV',
  dsp: 'DSP',
  ocr: 'OCR',
  auto: '自动',
};

/**
 * 多帧证据徽标：「2/3」= 3 帧里 2 帧给到这个取值（support_count/frame_count）。
 * 只有多帧运行才写这两个字段；单帧或无证据时不渲染 —— 不要造一个看起来像概率的数字。
 */
function evidenceBadge(tag: UnitTag): string {
  const support = tag.supportCount;
  const total = tag.frameCount;
  if (support === null || support === undefined || !total || total < 2) return '';
  return ` <span class="tag__ev" title="多帧一致度（支持帧数/解析帧数）">${support}/${total}</span>`;
}

function tagEditor(unit: DrawerUnit): string {
  return unit.tags
    .map(
      (tag) => `
      <span class="tag-edit" data-source="${esc(tag.source)}" data-tag="${esc(tag.name)}">
        <span class="tag-edit__src">${esc(SOURCE_LABELS[tag.source] ?? tag.source)}</span>
        <span>${esc(tag.name)}</span>
        ${evidenceBadge(tag)}
        ${tag.source === 'user' ? `<button class="tag-edit__x" type="button" data-remove-tag="${esc(tag.name)}" aria-label="删除标签">✕</button>` : ''}
      </span>`,
    )
    .join('');
}

function mediaBlock(unit: DrawerUnit): string {
  if (unit.asset_kind === 'image') {
    return `
      <div class="media-frame">
        <img src="${esc(unit.media.image)}" alt="" onerror="this.parentElement.innerHTML='<div class=&quot;media-frame__ph&quot;>图片不可读</div>'" />
      </div>`;
  }
  if (unit.asset_kind === 'audio') {
    return `
      <div class="media-frame" style="aspect-ratio:auto;padding:26px 0">
        <div class="media-frame__ph" style="margin-bottom:10px">${esc(unit.asset_name)}</div>
        <audio controls preload="metadata" src="${esc(unit.media.audio)}" data-audio-mode="asset"></audio>
      </div>
      <div class="scrub"><div class="scrub__fill" data-scrub></div></div>`;
  }
  // 视频：画面 / 声音两态。video 指向该单元的独立切片（不是整片）。
  // 源文件没有音轨时不渲染「仅声音」和 <audio>，避免 /media/unit/{id}/audio 回 415。
  const silent = unit.media.hasAudio === false;
  const toolbar = silent
    ? ''
    : `<div class="toolbar" style="margin-bottom:8px">
      <button class="btn" type="button" data-media-mode="video">画面</button>
      <button class="btn" type="button" data-media-mode="audio">仅声音</button>
    </div>`;
  const audioFrame = silent
    ? ''
    : `<div class="media-frame" data-audio-frame hidden style="aspect-ratio:auto;padding:26px 0">
      <audio controls preload="auto" src="${esc(unit.media.audio)}"></audio>
    </div>`;
  return `
    ${toolbar}
    <div class="media-frame" data-video-frame>
      <video controls preload="auto" playsinline src="${esc(unit.media.video)}"></video>
      <div class="media-frame__loading" data-video-loading>正在准备当前片段…</div>
    </div>
    ${audioFrame}
    <div class="scrub"><div class="scrub__fill" data-scrub></div></div>
    <div class="media-bar">
      <span>片段 ${rangeText(unit)}</span>
      <span class="dot"></span>
      <span>${silent ? '源文件无音轨' : '只播放当前片段'}</span>
    </div>`;
}

function render(unit: DrawerUnit): void {
  if (titleEl) titleEl.textContent = `#${unit.idx} · ${unit.asset_name}`;
  if (subEl) subEl.textContent = `单元 #${unit.id} · ${rangeText(unit)}${unit.is_ad ? ' · 广告' : ''}`;
  if (!body) return;

  const meta: [string, string][] = [
    ['类型', unit.asset_kind],
    ['景别', unit.shot_type ?? '—'],
    ['内容', unit.content ?? '—'],
    ['效价', axisText(unit.valence, VALENCE_TEXT)],
    ['唤醒', axisText(unit.arousal, AROUSAL_TEXT)],
    ['节奏', unit.pace ?? '—'],
    ['音频', unit.audio ?? '—'],
    ['建议用途', unit.suggested_use ?? '—'],
    ['描述来源', unit.description_source ?? '—'],
    ['文字行数', unit.text_lines === null ? '—' : String(unit.text_lines)],
  ];

  body.innerHTML = `
    ${mediaBlock(unit)}

    <div class="block">
      <div class="block__head">
        <span class="block__title">描述</span>
        <span class="save-state" data-save-state>已保存</span>
      </div>
      <textarea rows="4" data-description placeholder="写一句人读得懂的画面描述…">${esc(unit.description ?? '')}</textarea>
      <div class="media-bar" style="margin-top:8px">
        <span>${unit.description_source === 'user' ? '人工描述（机器重跑不会覆盖）' : '编辑后保存为人工描述'}</span>
      </div>
    </div>

    <div class="block">
      <div class="block__head">
        <span class="block__title">标签</span>
        <span class="faint" style="font-size:11px">机器标签只读，人工标签可删</span>
      </div>
      <div class="tag-editor" data-tag-editor>${tagEditor(unit)}</div>
      <div class="tag-input">
        <input type="text" data-tag-input placeholder="新增标签（回车提交）" maxlength="32" />
        <button type="button" data-tag-add>添加</button>
      </div>
    </div>

    <div class="block">
      <div class="block__head"><span class="block__title">单元信息</span></div>
      <div class="kv">
        ${meta
          .map(
            ([label, value]) =>
              `<div><span>${esc(label)}</span><b>${esc(value)}</b></div>`,
          )
          .join('')}
      </div>
      ${
        unit.featuresList && unit.featuresList.length
          ? `<div class="kv" style="margin-top:8px">
              ${unit.featuresList
                .map((item) => `<div><span>${esc(item.label)}</span><b>${esc(item.value)}</b></div>`)
                .join('')}
            </div>`
          : ''
      }
    </div>

    ${
      unit.ocr_text
        ? `<details class="raw"><summary>图中文字（OCR）</summary><pre>${esc(unit.ocr_text)}</pre></details>`
        : ''
    }
  `;

  bindMedia(unit);
  bindEditing(unit);
}

/**
 * clip：文件本身就是当前片段（视频切片 / 抽出的音轨），从 0 播到自然结束。
 * asset-range：音频资产是整首文件，需要 seek 到 start_time、到 end_time 停。
 */
type PlaybackMode = 'clip' | 'asset-range';

function bindMedia(unit: DrawerUnit): void {
  if (!body) return;
  const scrub = body.querySelector<HTMLElement>('[data-scrub]');
  const loading = body.querySelector<HTMLElement>('[data-video-loading]');

  const attach = (el: HTMLMediaElement, mode: PlaybackMode) => {
    const start = unit.start_time ?? 0;
    const end = unit.end_time;
    const rangeSpan = end !== null && end > start ? end - start : unit.duration;

    if (mode === 'asset-range' && start > 0) {
      const seek = () => {
        try {
          el.currentTime = start;
        } catch {
          /* 元数据还没就绪 */
        }
      };
      if (el.readyState >= 1) seek();
      else el.addEventListener('loadedmetadata', seek, { once: true });
    }

    const span = () => {
      if (mode === 'asset-range') return rangeSpan ?? 0;
      return Number.isFinite(el.duration) && el.duration > 0 ? el.duration : rangeSpan ?? 0;
    };

    const paint = () => {
      const total = span();
      if (!scrub || total <= 0) return;
      const elapsed = mode === 'asset-range' ? el.currentTime - start : el.currentTime;
      const ratio = Math.min(1, Math.max(0, elapsed / total));
      scrub.style.width = `${(ratio * 100).toFixed(1)}%`;
    };

    el.addEventListener('timeupdate', () => {
      // 整首音频兜底：到片段终点就停，不继续往后放。
      if (mode === 'asset-range' && end !== null && el.currentTime >= end) el.pause();
      paint();
    });
    el.addEventListener('ended', () => {
      el.pause();
      paint();
    });
    el.addEventListener('error', () => {
      loading?.setAttribute('hidden', '');
      toast('媒体加载失败，源文件可能已被移动', { kind: 'error' });
    });
  };

  const video = body.querySelector<HTMLVideoElement>('[data-video-frame] video');
  if (video) {
    attach(video, 'clip');
    const ready = () => loading?.setAttribute('hidden', '');
    video.addEventListener('loadeddata', ready, { once: true });
    video.addEventListener('canplay', ready, { once: true });
  }

  const assetAudio = body.querySelector<HTMLAudioElement>('[data-audio-mode="asset"]');
  if (assetAudio) attach(assetAudio, 'asset-range');

  body.querySelectorAll<HTMLElement>('[data-media-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const next = btn.dataset.mediaMode;
      const videoFrame = body.querySelector<HTMLElement>('[data-video-frame]');
      const audioFrame = body.querySelector<HTMLElement>('[data-audio-frame]');
      if (!videoFrame || !audioFrame) return;
      const showVideo = next !== 'audio';
      videoFrame.hidden = !showVideo;
      audioFrame.hidden = showVideo;
      const media = showVideo ? videoFrame.querySelector('video') : audioFrame.querySelector('audio');
      if (media && !(media as HTMLMediaElement).dataset.bound) {
        (media as HTMLMediaElement).dataset.bound = '1';
        attach(media as HTMLMediaElement, 'clip');
      }
    });
  });
}

async function api(url: string, init: RequestInit = {}): Promise<any> {
  const response = await fetch(url, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init.headers ?? {}) },
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const message = payload.error || `请求失败（${response.status}）`;
    throw new Error(payload.hint ? `${message}：${payload.hint}` : message);
  }
  return payload;
}

function refreshTags(unit: DrawerUnit): void {
  const editor = body?.querySelector<HTMLElement>('[data-tag-editor]');
  if (editor) editor.innerHTML = tagEditor(unit);
  bindTagActions(unit);
}

function syncCard(unit: DrawerUnit): void {
  const card = document.querySelector<HTMLElement>(`[data-unit-card="${unit.id}"]`);
  if (!card) return;
  const tags = card.querySelector<HTMLElement>('.tags');
  if (tags) {
    tags.innerHTML = unit.tags
      .slice(0, 8)
      .map(
        (tag) =>
          `<span class="tag${tag.source === 'user' ? ' tag--user' : ''}" data-cat="${esc(tag.category)}">${esc(tag.name)}${evidenceBadge(tag)}</span>`,
      )
      .join('');
  }
}

function bindTagActions(unit: DrawerUnit): void {
  if (!body) return;
  body.querySelectorAll<HTMLButtonElement>('[data-remove-tag]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const name = btn.dataset.removeTag || '';
      if (!name) return;
      try {
        const payload = await api(`/api/units/${unit.id}/tags?name=${encodeURIComponent(name)}`, {
          method: 'DELETE',
        });
        if (payload.unit) {
          Object.assign(unit, payload.unit);
          refreshTags(unit);
          syncCard(unit);
          toast(`已删除标签「${name}」`, { kind: 'ok' });
        }
      } catch (error) {
        toast(error instanceof Error ? error.message : '删除失败', { kind: 'error' });
      }
    });
  });
}

function bindEditing(unit: DrawerUnit): void {
  if (!body) return;
  bindTagActions(unit);

  const input = body.querySelector<HTMLInputElement>('[data-tag-input]');
  const addBtn = body.querySelector<HTMLButtonElement>('[data-tag-add]');
  const saveState = body.querySelector<HTMLElement>('[data-save-state]');

  const addTag = async () => {
    const name = (input?.value || '').trim();
    if (!name) return;
    try {
      const payload = await api(`/api/units/${unit.id}/tags`, {
        method: 'POST',
        body: JSON.stringify({ name }),
      });
      if (input) input.value = '';
      if (payload.unit) {
        Object.assign(unit, payload.unit);
        refreshTags(unit);
        syncCard(unit);
        toast(`已添加标签「${name}」`, { kind: 'ok' });
      }
    } catch (error) {
      toast(error instanceof Error ? error.message : '添加失败', { kind: 'error' });
    }
  };

  addBtn?.addEventListener('click', addTag);
  input?.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      void addTag();
    }
  });

  const textarea = body.querySelector<HTMLTextAreaElement>('[data-description]');
  if (!textarea) return;
  let lastSaved = textarea.value;

  const save = async () => {
    const value = textarea.value;
    if (value === lastSaved) return;
    try {
      const payload = await api(`/api/units/${unit.id}/description`, {
        method: 'PATCH',
        body: JSON.stringify({ description: value }),
      });
      lastSaved = value;
      unit.description = value || null;
      unit.description_source = 'user';
      if (payload.unit) Object.assign(unit, payload.unit);
      if (saveState) {
        saveState.textContent = '已保存';
        saveState.classList.add('is-on');
        window.setTimeout(() => saveState.classList.remove('is-on'), 1600);
      }
      const cardDesc = document.querySelector<HTMLElement>(
        `[data-unit-card="${unit.id}"] .clip-card__desc`,
      );
      if (cardDesc) {
        cardDesc.textContent = value || '（无描述）';
        cardDesc.classList.toggle('is-empty', !value);
      }
    } catch (error) {
      toast(error instanceof Error ? error.message : '保存失败', { kind: 'error' });
    }
  };

  textarea.addEventListener('input', () => {
    window.clearTimeout(saveTimer);
    saveTimer = window.setTimeout(save, 900);
  });
  textarea.addEventListener('blur', save);
  textarea.addEventListener('keydown', (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
      event.preventDefault();
      void save();
    }
  });
}

export async function openUnit(id: number): Promise<void> {
  if (!drawer || !body) return;
  lastFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  drawer.classList.add('is-open');
  drawer.setAttribute('aria-hidden', 'false');
  document.body.style.overflow = 'hidden';
  if (titleEl) titleEl.textContent = '加载中…';
  if (subEl) subEl.textContent = '';
  body.innerHTML = '<div class="skeleton" style="height:220px"></div><div class="skeleton" style="height:90px"></div>';

  try {
    const unit = (await api(`/api/units/${id}`)) as DrawerUnit;
    render(unit);
  } catch (error) {
    body.innerHTML = `<div class="notice"><span>⚠</span><div><b>加载失败</b><p style="margin:6px 0 0">${esc(
      error instanceof Error ? error.message : String(error),
    )}</p></div></div>`;
  }
}

export function closeDrawer(): void {
  if (!drawer) return;
  drawer.classList.remove('is-open');
  drawer.setAttribute('aria-hidden', 'true');
  document.body.style.overflow = '';
  lastFocus?.focus();
}

document.addEventListener('click', (event) => {
  const target = event.target as HTMLElement | null;
  if (!target) return;

  const open = target.closest<HTMLElement>('[data-open-unit]');
  if (open) {
    event.preventDefault();
    const id = Number(open.dataset.openUnit);
    if (Number.isFinite(id) && id > 0) void openUnit(id);
    return;
  }

  if (target.closest('[data-drawer-close]')) {
    closeDrawer();
    return;
  }

  const thumbs = target.closest<HTMLElement>('[data-gen-thumbs]');
  if (thumbs) {
    const assetId = Number(thumbs.dataset.genThumbs);
    if (!Number.isFinite(assetId) || assetId <= 0) return;
    thumbs.setAttribute('disabled', 'true');
    void api(`/api/assets/${assetId}/thumbs`, { method: 'POST' })
      .then((payload: { started?: boolean; running?: boolean; message?: string }) => {
        toast(payload.message || '已开始生成缩略图，稍后刷新页面', { kind: 'ok' });
        // 后台任务：4K 长片可能要几分钟，不阻塞等待，用户完成后自行刷新
        window.setTimeout(() => thumbs.removeAttribute('disabled'), 1500);
      })
      .catch((error: unknown) => {
        thumbs.removeAttribute('disabled');
        toast(error instanceof Error ? error.message : '生成失败', { kind: 'error' });
      });
  }
});

document.addEventListener('keydown', (event) => {
  if (event.key !== 'Escape') return;
  if (drawer?.classList.contains('is-open')) closeDrawer();
});
